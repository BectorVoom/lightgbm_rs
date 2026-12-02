//! cubecl 0.11 compatibility seam.
//!
//! cubecl 0.11 replaced the runtime-generic `ComputeClient<R>` with a single
//! type-erased [`cubecl::client::Client`] and stopped re-exporting the
//! [`Runtime`] trait from the facade crate. This crate's whole API (and every
//! crate above it) is written against a runtime-typed client, which also drives
//! type inference of the backend's runtime at every call site. Rather than erase
//! that type across the workspace, [`ComputeClient<R>`] keeps the runtime as a
//! zero-cost phantom tag over the untyped client and derefs to it, so kernel
//! launches (`&Client`) and every client method work unchanged.

use core::marker::PhantomData;
use core::ops::Deref;

pub use cubecl::client::Client;
pub use cubecl_runtime::runtime::Runtime;

/// A cubecl [`Client`] tagged with the runtime `R` it was created for.
pub struct ComputeClient<R: Runtime> {
    inner: Client,
    _runtime: PhantomData<fn() -> R>,
}

impl<R: Runtime> ComputeClient<R> {
    /// Tag an untyped client as belonging to runtime `R`.
    #[must_use]
    pub fn from_client(inner: Client) -> Self {
        Self {
            inner,
            _runtime: PhantomData,
        }
    }

    /// The compute client for `device` on runtime `R` (initializing the server on
    /// first use) — the cubecl 0.10 `R::client(device)` entry point.
    #[must_use]
    pub fn load(device: &R::Device) -> Self {
        Self::from_client(R::client(device))
    }

    /// The untyped cubecl client.
    #[must_use]
    pub fn client(&self) -> &Client {
        &self.inner
    }

    /// Unwrap into the untyped cubecl client.
    #[must_use]
    pub fn into_client(self) -> Client {
        self.inner
    }
}

impl<R: Runtime> Clone for ComputeClient<R> {
    fn clone(&self) -> Self {
        Self::from_client(self.inner.clone())
    }
}

impl<R: Runtime> core::fmt::Debug for ComputeClient<R> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ComputeClient")
            .field("runtime", &core::any::type_name::<R>())
            .finish_non_exhaustive()
    }
}

impl<R: Runtime> Deref for ComputeClient<R> {
    type Target = Client;

    fn deref(&self) -> &Client {
        &self.inner
    }
}

impl<R: Runtime> AsRef<Client> for ComputeClient<R> {
    fn as_ref(&self) -> &Client {
        &self.inner
    }
}
