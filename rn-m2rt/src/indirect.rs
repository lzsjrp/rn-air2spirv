// SPDX-License-Identifier: LGPL-3.0-or-later
//! Indirect command buffers of dispatches: the commands lie in the card's memory, where the CPU, a kernel and a blit write them.

use std::ops::Range;
use std::ptr::null_mut;

use metal2vulkan_runtime as rt;
use rt::IndirectCommandType as Type;

use crate::encode::said;
use crate::{call, give, take, Buffer, Device, Pipeline};

/// MTLIndirectCommandBufferDescriptor, of what a dispatch reads.
#[repr(C)]
pub struct Descriptor {
    command_types: u64,
    inherit_pipeline_state: u32,
    inherit_buffers: u32,
    max_kernel_buffers: u32,
    max_kernel_threadgroup_memory: u32,
}

/// `count` commands from `start`. One past u32 saturates, and the runtime refuses it as past the buffer's commands.
fn commands(start: u32, count: u32) -> Range<u32> {
    start..start.saturating_add(count)
}

#[no_mangle]
pub unsafe extern "C" fn rn_rt_indirect_new(d: *mut Device, descriptor: *const Descriptor, count: u32) -> *mut rt::IndirectCommandBuffer {
    call(null_mut(), || {
        let asked = &*descriptor;
        // Draws would take VK_EXT_device_generated_commands where the driver has it, which RedNavi has not run on its cards.
        let dispatches = (Type::CONCURRENT_DISPATCH | Type::CONCURRENT_DISPATCH_THREADS).bits();
        if asked.command_types == 0 || asked.command_types & !dispatches != 0 {
            return Err(format!("an indirect command buffer of command types {:#x}: only dispatches are built", asked.command_types));
        }
        let mut made = rt::IndirectCommandBufferDescriptor::new();
        made.command_types = Type::from_bits(asked.command_types);
        made.inherit_pipeline_state = asked.inherit_pipeline_state != 0;
        made.inherit_buffers = asked.inherit_buffers != 0;
        made.max_kernel_buffer_bind_count = asked.max_kernel_buffers;
        made.max_kernel_threadgroup_memory_bind_count = asked.max_kernel_threadgroup_memory;
        (*d).device.new_indirect_command_buffer(&made, count).map(give).map_err(|e| e.to_string())
    })
}

#[no_mangle]
pub unsafe extern "C" fn rn_rt_indirect_free(i: *mut rt::IndirectCommandBuffer) {
    take(i)
}

#[no_mangle]
pub unsafe extern "C" fn rn_rt_indirect_gpu_resource_id(i: *const rt::IndirectCommandBuffer) -> u64 {
    (*i).gpu_resource_id()
}

#[no_mangle]
pub unsafe extern "C" fn rn_rt_indirect_reset(i: *const rt::IndirectCommandBuffer, start: u32, count: u32) -> i32 {
    call(0, || said((*i).reset(commands(start, count))))
}

/// Makes `set` on command `at`.
unsafe fn command(i: *const rt::IndirectCommandBuffer, at: u32, set: impl FnOnce(rt::IndirectComputeCommand) -> Result<(), rt::Error>) -> i32 {
    call(0, || said((*i).indirect_compute_command(at).and_then(set)))
}

#[no_mangle]
pub unsafe extern "C" fn rn_rt_indirect_set_pipeline(i: *const rt::IndirectCommandBuffer, at: u32, p: *const Pipeline) -> i32 {
    command(i, at, |c| c.set_compute_pipeline_state((*p).state()))
}

#[no_mangle]
pub unsafe extern "C" fn rn_rt_indirect_set_buffer(i: *const rt::IndirectCommandBuffer, at: u32, b: *const Buffer, offset: u64, index: u32) -> i32 {
    command(i, at, |c| c.set_kernel_buffer(b.as_ref().map(|b| &b.buffer), offset, index))
}

#[no_mangle]
pub unsafe extern "C" fn rn_rt_indirect_set_threadgroup_memory(i: *const rt::IndirectCommandBuffer, at: u32, length: u32, index: u32) -> i32 {
    command(i, at, |c| c.set_threadgroup_memory_length(length, index))
}

#[no_mangle]
pub unsafe extern "C" fn rn_rt_indirect_set_imageblock(i: *const rt::IndirectCommandBuffer, at: u32, width: u32, height: u32) -> i32 {
    command(i, at, |c| c.set_imageblock_size(width, height))
}

#[no_mangle]
pub unsafe extern "C" fn rn_rt_indirect_set_stage_in_region(
    i: *const rt::IndirectCommandBuffer,
    at: u32,
    origin: *const [u32; 3],
    size: *const [u32; 3],
) -> i32 {
    command(i, at, |c| {
        c.set_stage_in_region(rt::Region { origin: *origin, size: *size });
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn rn_rt_indirect_set_barrier(i: *const rt::IndirectCommandBuffer, at: u32, barrier: i32) -> i32 {
    command(i, at, |c| if barrier != 0 { c.set_barrier() } else { c.clear_barrier() })
}

#[no_mangle]
pub unsafe extern "C" fn rn_rt_indirect_dispatch_threadgroups(
    i: *const rt::IndirectCommandBuffer,
    at: u32,
    groups: *const [u32; 3],
    threads: *const [u32; 3],
) -> i32 {
    command(i, at, |c| c.concurrent_dispatch_threadgroups(*groups, *threads))
}

#[no_mangle]
pub unsafe extern "C" fn rn_rt_indirect_dispatch_threads(
    i: *const rt::IndirectCommandBuffer,
    at: u32,
    grid: *const [u32; 3],
    threads: *const [u32; 3],
) -> i32 {
    command(i, at, |c| c.concurrent_dispatch_threads(*grid, *threads))
}
