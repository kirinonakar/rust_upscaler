use anyhow::{ensure, Result};
use half::f16;
use image::RgbImage;
use ort::{session::Session, value::Value};

const CONTEXT: usize = 32;
const FADE: usize = 16;

#[derive(Clone, Copy)]
struct Axis {
    origin: usize,
    len: usize,
    padded: usize,
    start: usize,
    end: usize,
    limit: usize,
}

impl Axis {
    fn new(start: usize, limit: usize, size: usize) -> Self {
        let end = (start + size).min(limit);
        let origin = start.saturating_sub(CONTEXT);
        let len = (end + CONTEXT).min(limit) - origin;
        Self {
            origin,
            len,
            padded: len.next_multiple_of(32),
            start,
            end,
            limit,
        }
    }

    fn source(self, i: usize) -> u32 {
        // Reflect without repeating the edge, including very short axes.
        let offset = if i < self.len {
            i
        } else if self.len == 1 {
            0
        } else {
            let edge = self.len - 1;
            edge - (i % (2 * edge)).abs_diff(edge)
        };
        (self.origin + offset) as u32
    }

    // (destination coordinate, model coordinate, weight, prior)
    fn samples(self, scale: usize) -> impl Iterator<Item = (usize, usize, f32, f32)> {
        let begin = self.start.saturating_sub(FADE) * scale;
        let stop = (self.end + FADE).min(self.limit) * scale;
        let span = (2 * FADE * scale) as f32;
        (begin..stop).map(move |i| {
            let (weight, prior) = if self.start > 0 && i < (self.start + FADE) * scale {
                let a = ((i - begin) as f32 + 0.5) / span;
                (a, 1.0 - a)
            } else if self.end < self.limit && i >= (self.end - FADE) * scale {
                ((((self.end + FADE) * scale - i) as f32 - 0.5) / span, 0.0)
            } else {
                (1.0, 0.0)
            };
            (i, i - self.origin * scale, weight, prior)
        })
    }
}

fn scale_for(dims: &[i64], w: usize, h: usize) -> Result<usize> {
    let ([3, oh, ow] | [1, 3, oh, ow]) = dims else {
        anyhow::bail!("Expected RGB CHW or NCHW output, got {dims:?}");
    };
    let scale = usize::try_from(*oh)? / h;
    ensure!(
        scale > 0
            && scale * h == *oh as usize
            && scale.checked_mul(w) == Some(usize::try_from(*ow)?),
        "Invalid upscale dimensions {w}x{h} -> {ow}x{oh}"
    );
    Ok(scale)
}

fn assemble<T: Copy + Into<f32>>(out: &mut RgbImage, data: &[T], x: Axis, y: Axis, scale: usize) {
    let stride = x.padded * scale;
    let plane = stride * y.padded * scale;
    let width = out.width() as usize;
    let cols: Vec<_> = x.samples(scale).collect();
    let bytes: &mut [u8] = out.as_mut();
    for (dy, sy, wy, above) in y.samples(scale) {
        for &(dx, sx, wx, left) in &cols {
            let src = sy * stride + sx;
            let dst = (dy * width + dx) * 3;
            // Normalize over visited tiles only. The previous row already
            // contains its complete horizontal blend at four-way crossings.
            let prior = above + wy * left;
            let alpha = if prior == 0.0 {
                1.0
            } else {
                wy * wx / (prior + wy * wx)
            };
            for c in 0..3 {
                let value = (data[src + c * plane].into() * 255.0) as u8;
                let old = &mut bytes[dst + c];
                *old = if alpha == 1.0 {
                    value
                } else {
                    (*old as f32 + alpha * (value as f32 - *old as f32)).round() as u8
                };
            }
        }
    }
}

pub fn upscale(
    img: &RgbImage,
    session: &mut Session,
    size: usize,
    check: impl Fn() -> Result<()>,
    mut progress: impl FnMut(usize, usize),
) -> Result<RgbImage> {
    ensure!(
        size >= CONTEXT && img.width() > 0 && img.height() > 0,
        "Invalid tile or image size"
    );
    let (w, h) = (img.width() as usize, img.height() as usize);
    let inputs: Vec<_> = session
        .inputs()
        .iter()
        .map(|i| {
            (
                i.name().to_owned(),
                i.dtype().tensor_type() == Some(ort::tensor::TensorElementType::Float16),
            )
        })
        .collect();
    let total = w.div_ceil(size) * h.div_ceil(size);
    let mut done = 0;
    let mut out = RgbImage::default();
    for top in (0..h).step_by(size) {
        let y = Axis::new(top, h, size);
        for left in (0..w).step_by(size) {
            check()?;
            let x = Axis::new(left, w, size);
            let plane = x.padded * y.padded;
            let mut data = vec![0f32; 3 * plane];
            for j in 0..y.padded {
                for i in 0..x.padded {
                    let pixel = img.get_pixel(x.source(i), y.source(j));
                    for c in 0..3 {
                        data[c * plane + j * x.padded + i] = pixel[c] as f32 * (1.0 / 255.0);
                    }
                }
            }
            let shape = [1, 3, y.padded, x.padded];
            let mut feed = Vec::new();
            for (name, fp16) in &inputs {
                let value = if name == "alpha" {
                    Value::from_array((Vec::<i64>::new(), vec![1i64]))?.into_dyn()
                } else if *fp16 {
                    Value::from_array((
                        shape,
                        data.iter().copied().map(f16::from_f32).collect::<Vec<_>>(),
                    ))?
                    .into_dyn()
                } else {
                    Value::from_array((shape, data.clone()))?.into_dyn()
                };
                feed.push((name.as_str(), value));
            }
            check()?;
            let outputs = session.run(feed)?;
            check()?;
            let (_, output) = outputs
                .iter()
                .next()
                .ok_or_else(|| anyhow::anyhow!("No model output"))?;
            let scale = scale_for(
                output
                    .dtype()
                    .tensor_shape()
                    .ok_or_else(|| anyhow::anyhow!("Expected tensor output"))?,
                x.padded,
                y.padded,
            )?;
            let width = u32::try_from(
                w.checked_mul(scale)
                    .ok_or_else(|| anyhow::anyhow!("Output too wide"))?,
            )?;
            let height = u32::try_from(
                h.checked_mul(scale)
                    .ok_or_else(|| anyhow::anyhow!("Output too tall"))?,
            )?;
            if done == 0 {
                let len = (width as usize)
                    .checked_mul(height as usize)
                    .and_then(|pixels| pixels.checked_mul(3))
                    .ok_or_else(|| anyhow::anyhow!("Output image too large"))?;
                let mut bytes = Vec::new();
                bytes.try_reserve_exact(len)?;
                bytes.resize(len, 0);
                out = RgbImage::from_raw(width, height, bytes)
                    .ok_or_else(|| anyhow::anyhow!("Invalid output dimensions"))?;
            }
            ensure!(
                out.dimensions() == (width, height),
                "Model scale changed between tiles"
            );
            if let Ok((_, slice)) = output.try_extract_tensor::<f32>() {
                assemble(&mut out, slice, x, y, scale);
            } else {
                let (_, slice) = output.try_extract_tensor::<f16>()?;
                assemble(&mut out, slice, x, y, scale);
            }
            done += 1;
            progress(done, total);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_after_first_tile() -> Result<()> {
        let mut session =
            Session::builder()?.commit_from_memory(include_bytes!("../tests/fixtures/nearest4x.onnx"))?;
        let stop = crate::StopFlag::default();
        let mut done = 0;
        let result = upscale(&RgbImage::new(513, 10), &mut session, 256, || stop.check(), |i, _| {
            done = i;
            stop.0.store(true, std::sync::atomic::Ordering::Relaxed);
        });
        assert_eq!(result.unwrap_err().to_string(), "Stopped");
        assert_eq!(done, 1);
        Ok(())
    }

    #[test]
    fn nearest_4x_preserves_every_pixel_across_tiles() -> Result<()> {
        // Opset 13 Resize, asymmetric coordinates, nearest floor, scales [1,1,4,4].
        let mut builder = Session::builder()?;
        if std::env::var_os("UPSCALER_TEST_DIRECTML").is_some() {
            use ort::execution_providers::DirectMLExecutionProvider;
            builder = builder.with_execution_providers([DirectMLExecutionProvider::default()
                .build()
                .error_on_failure()])?;
        }
        let mut session =
            builder.commit_from_memory(include_bytes!("../tests/fixtures/nearest4x.onnx"))?;
        for (w, h, size) in [
            (1000, 100, 512),
            (100, 1000, 256),
            (257, 259, 256),
            (1, 3, 256),
        ] {
            let input =
                RgbImage::from_fn(w, h, |x, y| image::Rgb([x as u8, y as u8, (x ^ y) as u8]));
            let mut last = (0, 0);
            let out = upscale(&input, &mut session, size, || Ok(()), |i, n| last = (i, n))?;
            let count = (w as usize).div_ceil(size) * (h as usize).div_ceil(size);
            assert_eq!(last, (count, count));
            assert_eq!(out.dimensions(), (w * 4, h * 4));
            for (x, y, pixel) in out.enumerate_pixels() {
                assert_eq!(pixel, input.get_pixel(x / 4, y / 4));
            }
        }
        Ok(())
    }

    #[test]
    fn reflection_and_shape_validation() {
        let a = Axis::new(0, 3, 256);
        assert_eq!(
            (0..9).map(|i| a.source(i)).collect::<Vec<_>>(),
            [0, 1, 2, 1, 0, 1, 2, 1, 0]
        );
        assert_eq!(Axis::new(0, 1, 256).source(31), 0);
        assert_eq!(scale_for(&[3, 512, 1024], 256, 128).unwrap(), 4);
        assert!(scale_for(&[1, 3, 511, 1024], 256, 128).is_err());
        assert!(scale_for(&[1, 3, 512, 512], 256, 128).is_err());
    }

    #[test]
    fn blend_crossing_matches_bilinear_weights() {
        let mut out = RgbImage::new(128, 128);
        for (left, top, value) in [(0, 0, 0), (64, 0, 80), (0, 64, 160), (64, 64, 240)] {
            let a = Axis::new(left, 128, 64);
            let b = Axis::new(top, 128, 64);
            assemble(
                &mut out,
                &vec![value as f32 / 255.; 3 * a.padded * b.padded],
                a,
                b,
                1,
            );
        }
        for (x, y, p) in out.enumerate_pixels() {
            let ramp = |i: u32| ((i as f32 - 47.5) / 32.).clamp(0., 1.);
            assert!((p[0] as f32 - (80. * ramp(x) + 160. * ramp(y))).abs() <= 1.5);
        }
    }
}
