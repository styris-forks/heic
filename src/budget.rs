//! A decode's memory budget: [`crate::Limits::max_memory_bytes`] enforced on
//! what is really allocated, rather than estimated.
//!
//! Each decode request gets one [`Budget`], shared by every thread and every
//! nested item it decodes. Each large allocation is charged to it before it's
//! made, and the [`Charge`] that comes back gives its bytes back when it's
//! dropped, so it's kept with the allocation for as long as that lives,
//! usually in a [`Metered`]. Going over the limit is a
//! [`HeicError::LimitExceeded`](crate::HeicError::LimitExceeded), never an
//! allocation that's made anyway.

use alloc::sync::Arc;
use core::ops::{Deref, DerefMut};
use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// Allocations smaller than this aren't counted, so the many small ones a
/// decode makes cost nothing. What they add up to is slack to allow for when
/// picking a limit, along with the container's own parse and other crates'
/// allocations, which aren't counted either.
pub(crate) const COUNTED_FROM: u64 = 64 * 1024;

#[derive(Debug)]
struct Counter {
    limit: usize,
    used: AtomicUsize,
    #[cfg(test)]
    peak: AtomicUsize,
}

/// What a decode may still allocate, or nothing to count against when its
/// limits don't cap memory.
#[derive(Clone, Debug, Default)]
pub(crate) struct Budget(Option<Arc<Counter>>);

/// The budget a charge would have gone over.
#[derive(Debug)]
pub(crate) struct Exceeded;

impl Budget {
    pub(crate) const NONE: Self = Self(None);

    pub(crate) fn new(limit: Option<u64>) -> Self {
        Self(limit.map(|limit| {
            Arc::new(Counter {
                limit: usize::try_from(limit).unwrap_or(usize::MAX),
                used: AtomicUsize::new(0),
                #[cfg(test)]
                peak: AtomicUsize::new(0),
            })
        }))
    }

    /// What's charged now, and the most that's been charged at once.
    #[cfg(test)]
    pub(crate) fn used_and_peak(&self) -> (usize, usize) {
        self.0.as_ref().map_or((0, 0), |counter| {
            (counter.used.load(Relaxed), counter.peak.load(Relaxed))
        })
    }

    pub(crate) fn is_counted(&self) -> bool {
        self.0.is_some()
    }

    /// Counts `bytes` against the budget, before they're allocated.
    pub(crate) fn charge(&self, bytes: u64) -> Result<Charge, Exceeded> {
        let Some(counter) = &self.0 else {
            return Ok(Charge::NONE);
        };
        if bytes < COUNTED_FROM {
            return Ok(Charge::NONE);
        }
        let bytes = usize::try_from(bytes).map_err(|_| Exceeded)?;
        let mut used = counter.used.load(Relaxed);
        loop {
            let next = used
                .checked_add(bytes)
                .filter(|&n| n <= counter.limit)
                .ok_or(Exceeded)?;
            match counter
                .used
                .compare_exchange_weak(used, next, Relaxed, Relaxed)
            {
                Ok(_) => {
                    #[cfg(test)]
                    counter.peak.fetch_max(next, Relaxed);
                    break;
                }
                Err(now) => used = now,
            }
        }
        Ok(Charge {
            counter: Some(counter.clone()),
            bytes,
        })
    }
}

/// Bytes counted against a [`Budget`], given back when this is dropped.
#[must_use]
#[derive(Debug)]
pub(crate) struct Charge {
    counter: Option<Arc<Counter>>,
    bytes: usize,
}

impl Charge {
    pub(crate) const NONE: Self = Self {
        counter: None,
        bytes: 0,
    };

    /// Takes over `other`'s bytes, to give them back together. Both are
    /// charged to the same budget.
    pub(crate) fn absorb(&mut self, mut other: Charge) {
        self.bytes += core::mem::take(&mut other.bytes);
        if self.counter.is_none() {
            self.counter = other.counter.take();
        }
    }
}

impl Drop for Charge {
    fn drop(&mut self) {
        if let Some(counter) = &self.counter
            && self.bytes > 0
        {
            counter.used.fetch_sub(self.bytes, Relaxed);
        }
    }
}

/// A value and the charge for what it holds, dropped together.
#[derive(Debug)]
pub(crate) struct Metered<T> {
    value: T,
    charge: Charge,
}

impl<T> Metered<T> {
    pub(crate) fn new(value: T, charge: Charge) -> Self {
        Self { value, charge }
    }

    /// Adds the charge for something `self` has taken on.
    pub(crate) fn absorb(&mut self, charge: Charge) {
        self.charge.absorb(charge);
    }

    /// The value, once it leaves the decode its budget belongs to.
    pub(crate) fn into_inner(self) -> T {
        self.value
    }

    /// The value and its charge, for a value that's handed on to something
    /// that takes on its charge too.
    pub(crate) fn into_parts(self) -> (T, Charge) {
        (self.value, self.charge)
    }
}

impl<T> Deref for Metered<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.value
    }
}

impl<T> DerefMut for Metered<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn charges_are_refused_past_the_limit_and_given_back_when_dropped() {
        let budget = Budget::new(Some(4 * COUNTED_FROM));
        let a = budget.charge(3 * COUNTED_FROM).unwrap();
        assert!(budget.charge(2 * COUNTED_FROM).is_err());
        let mut b = budget.charge(COUNTED_FROM).unwrap();
        b.absorb(a);
        assert!(budget.charge(COUNTED_FROM).is_err());
        drop(b);
        assert!(budget.charge(4 * COUNTED_FROM).is_ok());
    }

    #[test]
    fn small_and_uncapped_charges_count_nothing() {
        let budget = Budget::new(Some(COUNTED_FROM));
        let _small = budget.charge(COUNTED_FROM - 1).unwrap();
        assert!(budget.charge(COUNTED_FROM).is_ok());
        assert!(Budget::NONE.charge(u64::MAX).is_ok());
    }
}
