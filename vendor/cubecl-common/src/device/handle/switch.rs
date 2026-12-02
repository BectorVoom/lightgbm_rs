//! LIGHTGBM_RS FORK (perf): runtime-selectable device transport.
//!
//! Upstream hardwires the channel transport on `multi_threading` targets: every
//! `submit`/`submit_blocking` crosses a channel to a dedicated runner thread. For a
//! launch+sync-heavy single-GPU workload on a small shared-vCPU host, the per-call
//! thread hop (send + wakeup + reschedule) can dominate dispatch cost, and every
//! blocking readback pays a two-way ping-pong.
//!
//! `CUBECL_DEVICE_INLINE=1` selects the reentrant-mutex transport instead: tasks run
//! inline on the calling thread under a reentrant mutex — zero thread hops, at the
//! price of the caller paying enqueue cost synchronously. Default (unset, or any other
//! value) is the upstream channel transport: byte-for-byte upstream behavior.
//!
//! The choice is process-global and latched on first use, so every handle in the
//! process agrees. `DeviceHandle::is_blocking()` reports it; its only callers gate
//! multi-device collectives, which the inline mode does not support (they panic,
//! exactly as upstream's non-channel configurations would).

use core::any::Any;
use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use super::{
    CallError, DeviceHandleSpec, ServiceCreationError, channel::ChannelDeviceHandle,
    reentrant::ReentrantMutexDeviceHandle,
};
use crate::device::{DeviceId, DeviceService, ServerUtilitiesHandle};

/// Programmatic default for the inline transport, consulted only when the
/// `CUBECL_DEVICE_INLINE` env var is UNSET. Lets an embedding application flip the
/// default without touching the process environment — the env var remains the
/// user-facing override in BOTH directions (`0` forces channel, `1` forces inline).
static INLINE_DEFAULT_ON: AtomicBool = AtomicBool::new(false);

/// See [`INLINE_DEFAULT_ON`]. Must be called before the first `DeviceHandle` use;
/// a no-op once the choice has latched.
pub fn set_device_inline_default(on: bool) {
    INLINE_DEFAULT_ON.store(on, Ordering::SeqCst);
}

fn inline_enabled() -> bool {
    static INLINE: OnceLock<bool> = OnceLock::new();
    *INLINE.get_or_init(|| match std::env::var("CUBECL_DEVICE_INLINE") {
        Ok(v) => v == "1" || v.eq_ignore_ascii_case("true"),
        Err(_) => INLINE_DEFAULT_ON.load(Ordering::SeqCst),
    })
}

/// The channel transport (upstream default) or the inline reentrant transport,
/// chosen once per process.
#[derive(Clone)]
pub enum SwitchDeviceHandle {
    /// Upstream: tasks cross a channel to the device's runner thread.
    Channel(ChannelDeviceHandle),
    /// Fork: tasks run on the calling thread under a reentrant mutex.
    Inline(ReentrantMutexDeviceHandle),
}

impl DeviceHandleSpec for SwitchDeviceHandle {
    // The upstream (channel) value; the real answer is `blocking()`.
    const BLOCKING: bool = false;

    fn blocking() -> bool {
        inline_enabled()
    }

    fn insert<S: DeviceService>(
        device_id: DeviceId,
        service: S,
    ) -> Result<Self, ServiceCreationError> {
        Ok(if inline_enabled() {
            Self::Inline(<ReentrantMutexDeviceHandle as DeviceHandleSpec>::insert(
                device_id, service,
            )?)
        } else {
            Self::Channel(<ChannelDeviceHandle as DeviceHandleSpec>::insert(
                device_id, service,
            )?)
        })
    }

    fn new<S: DeviceService>(device_id: DeviceId) -> Self {
        if inline_enabled() {
            Self::Inline(<ReentrantMutexDeviceHandle as DeviceHandleSpec>::new::<S>(
                device_id,
            ))
        } else {
            Self::Channel(<ChannelDeviceHandle as DeviceHandleSpec>::new::<S>(device_id))
        }
    }

    fn device_id(&self) -> DeviceId {
        match self {
            Self::Channel(h) => h.device_id(),
            Self::Inline(h) => h.device_id(),
        }
    }

    fn utilities(&self) -> ServerUtilitiesHandle {
        match self {
            Self::Channel(h) => h.utilities(),
            Self::Inline(h) => h.utilities(),
        }
    }

    fn flush_queue(&self) {
        match self {
            Self::Channel(h) => h.flush_queue(),
            Self::Inline(h) => h.flush_queue(),
        }
    }

    fn submit_blocking<'a, R: Send, T: FnOnce(&mut dyn Any) -> R + Send + 'a>(
        &self,
        task: T,
    ) -> Result<R, CallError> {
        match self {
            Self::Channel(h) => h.submit_blocking(task),
            Self::Inline(h) => h.submit_blocking(task),
        }
    }

    fn submit<T: FnOnce(&mut dyn Any) + Send + 'static>(&self, task: T) {
        match self {
            Self::Channel(h) => h.submit(task),
            Self::Inline(h) => h.submit(task),
        }
    }

    fn exclusive<R: Send, T: FnOnce() -> R + Send>(&self, task: T) -> Result<R, CallError> {
        match self {
            Self::Channel(h) => h.exclusive(task),
            Self::Inline(h) => h.exclusive(task),
        }
    }

    fn shutdown(device_id: DeviceId) {
        if inline_enabled() {
            <ReentrantMutexDeviceHandle as DeviceHandleSpec>::shutdown(device_id)
        } else {
            <ChannelDeviceHandle as DeviceHandleSpec>::shutdown(device_id)
        }
    }
}
