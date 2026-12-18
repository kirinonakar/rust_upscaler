use crate::MainWindow;
use slint::ComponentHandle;
use std::{cell::RefCell, rc::Rc, time::Instant};

#[derive(Default)]
struct Estimate {
    setup: f64,
    progress: f32,
    finish: Option<u64>,
}

impl Estimate {
    fn remaining(&mut self, seconds: f64, progress: f32) -> Option<u64> {
        // Keep the projected finish fixed between completed units of work.
        if progress > self.progress {
            self.progress = progress;
            self.finish =
                Some((self.setup + (seconds - self.setup) / f64::from(progress)).ceil() as u64);
        }
        self.finish
            .map(|end| end.saturating_sub(seconds as u64).max(1))
    }
}

fn clock(seconds: u64) -> String {
    format!(
        "{:02}:{:02}:{:02}",
        seconds / 3600,
        seconds / 60 % 60,
        seconds % 60
    )
}

pub fn start(ui: &MainWindow, status: &str) {
    ui.set_status_text(status.into());
    ui.set_progress(0.0);
    ui.set_is_processing(true);
    ui.invoke_refresh_time();
}

pub fn connect(ui: &MainWindow) {
    let weak = ui.as_weak();
    let job = Rc::new(RefCell::new(None::<(Instant, Estimate)>));
    ui.on_model_ready({
        let job = job.clone();
        move || {
            // Count model loading once, regardless of the number of tiles.
            if let Some((start, estimate)) = job.borrow_mut().as_mut() {
                estimate.setup = start.elapsed().as_secs_f64();
            }
        }
    });
    ui.on_refresh_time(move || {
        let Some(ui) = weak.upgrade() else { return };
        let mut job = job.borrow_mut();
        let running = ui.get_is_processing();
        if !running && job.is_none() {
            return;
        }
        let (start, estimate) = job.get_or_insert_with(|| (Instant::now(), Estimate::default()));
        let elapsed = start.elapsed();
        let seconds = elapsed.as_secs();
        ui.set_elapsed(clock(seconds).into());
        let remaining = if running {
            estimate.remaining(elapsed.as_secs_f64(), ui.get_progress())
        } else {
            *job = None;
            Some(0)
        };
        if let Some(left) = remaining {
            ui.set_remaining(clock(left).into());
            ui.set_total(clock(seconds + left).into());
        } else {
            ui.set_remaining("--:--:--".into());
            ui.set_total("--:--:--".into());
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn countdown_updates_on_completed_work() {
        let mut estimate = Estimate::default();
        assert_eq!(estimate.remaining(2.0, 0.0), None);
        assert_eq!(estimate.remaining(5.0, 0.25), Some(15));
        assert_eq!(estimate.remaining(8.0, 0.25), Some(12));
        assert_eq!(estimate.remaining(12.0, 0.5), Some(12));
        assert_eq!(estimate.remaining(26.0, 0.5), Some(1));
    }

    #[test]
    fn loading_is_not_repeated_for_each_tile() {
        let mut estimate = Estimate {
            setup: 10.0,
            ..Default::default()
        };
        assert_eq!(estimate.remaining(12.0, 0.25), Some(6));
    }

    #[test]
    fn duration_does_not_wrap_at_midnight() {
        assert_eq!(clock(0), "00:00:00");
        assert_eq!(clock(90061), "25:01:01");
    }
}
