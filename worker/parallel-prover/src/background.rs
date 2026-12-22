//! A value computed on another thread while the main thread works, with failures that can be
//! polled so the main thread stops early instead of finding out at the end.

use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    sync::mpsc,
};

use eyre::{eyre, Result};

pub struct Background<T> {
    name: &'static str,
    rx: mpsc::Receiver<Result<T>>,
    value: Option<T>,
    failure: Option<String>,
}

impl<T: Send + 'static> Background<T> {
    pub fn spawn(name: &'static str, f: impl FnOnce() -> Result<T> + Send + 'static) -> Self {
        let (tx, rx) = mpsc::channel();
        let spawned = std::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                let result = catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|payload| {
                    let message = payload
                        .downcast_ref::<&str>()
                        .map(|s| s.to_string())
                        .or_else(|| payload.downcast_ref::<String>().cloned())
                        .unwrap_or_else(|| "unknown panic".into());
                    Err(eyre!("panicked: {message}"))
                });
                let _ = tx.send(result);
            });
        let failure = spawned
            .err()
            .map(|e| format!("cannot start the thread: {e}"));
        Self {
            name,
            rx,
            value: None,
            failure,
        }
    }

    fn poll(&mut self) {
        if self.value.is_some() || self.failure.is_some() {
            return;
        }
        match self.rx.try_recv() {
            Ok(Ok(value)) => self.value = Some(value),
            Ok(Err(e)) => self.failure = Some(format!("{e:#}")),
            Err(mpsc::TryRecvError::Empty) => {}
            Err(mpsc::TryRecvError::Disconnected) => {
                self.failure = Some("the thread ended without a result".into())
            }
        }
    }

    fn failed(&self) -> Result<()> {
        match &self.failure {
            Some(message) => Err(eyre!("{}: {message}", self.name)),
            None => Ok(()),
        }
    }

    /// Fails if the thread has failed. Does not wait.
    pub fn check(&mut self) -> Result<()> {
        self.poll();
        self.failed()
    }

    /// Waits for the value.
    pub fn wait(mut self) -> Result<T> {
        self.poll();
        if self.value.is_none() && self.failure.is_none() {
            match self.rx.recv() {
                Ok(Ok(value)) => self.value = Some(value),
                Ok(Err(e)) => self.failure = Some(format!("{e:#}")),
                Err(_) => self.failure = Some("the thread ended without a result".into()),
            }
        }
        self.failed()?;
        Ok(self.value.take().expect("value or failure is set"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn delivers_the_value() {
        let mut bg = Background::spawn("value", || {
            std::thread::sleep(Duration::from_millis(20));
            Ok(7)
        });
        assert!(bg.check().is_ok());
        assert_eq!(bg.wait().unwrap(), 7);
    }

    #[test]
    fn a_failure_is_seen_by_polling_before_the_wait() {
        let mut bg = Background::<()>::spawn("load", || Err(eyre!("file missing")));
        let start = std::time::Instant::now();
        let err = loop {
            if let Err(e) = bg.check() {
                break e.to_string();
            }
            assert!(start.elapsed() < Duration::from_secs(10), "no failure seen");
            std::thread::sleep(Duration::from_millis(1));
        };
        assert_eq!(err, "load: file missing");
        // It keeps failing and the wait reports the same message.
        assert!(bg.check().is_err());
        assert_eq!(bg.wait().unwrap_err().to_string(), "load: file missing");
    }

    #[test]
    fn a_panic_is_a_failure() {
        let bg = Background::<()>::spawn("key", || panic!("bad key"));
        let err = bg.wait().unwrap_err().to_string();
        assert!(err.starts_with("key: panicked: bad key"), "{err}");
    }
}
