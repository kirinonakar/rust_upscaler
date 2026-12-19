use anyhow::{ensure, Context, Result};
use image::RgbImage;
use safetensors::{Dtype, SafeTensors};
use std::{
    ffi::{c_char, c_void, CStr, CString},
    path::{Path, PathBuf},
};

pub const NAME: &str = "kandinsky_image_sr_2.0_fp8.safetensors";
const SIZE: usize = 1024;

#[repr(C)]
struct Tile {
    width: i64,
    height: i64,
    x: i64,
    y: i64,
    flush: i64,
}

struct Api {
    _library: libloading::Library,
    sr_new: unsafe extern "C" fn(
        err: *mut c_char,
        m: *mut *mut c_void,
        bf16: i32,
        windows: *const f32,
    ) -> i32,
    sr_free: unsafe extern "C" fn(m: *mut c_void),
    sr_load: unsafe extern "C" fn(
        err: *mut c_char,
        m: *mut c_void,
        key: *const c_char,
        bytes: *const u8,
        dtype: i32,
        shape: *const i64,
        rank: usize,
    ) -> i32,
    sr_run: unsafe extern "C" fn(
        err: *mut c_char,
        m: *mut c_void,
        src: *const u8,
        dst: *mut u8,
        factor: i32,
        tile: *const Tile,
    ) -> i32,
}

fn checked(f: impl FnOnce(*mut c_char) -> i32) -> Result<()> {
    let mut err = [0; 4096];
    if f(err.as_mut_ptr()) != 0 {
        anyhow::bail!(
            "{}",
            unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy()
        );
    }
    Ok(())
}

pub fn files(root: &Path) -> Option<(PathBuf, PathBuf)> {
    [
        (root.join(NAME), root.join("ae.safetensors")),
        (
            root.join("diffusion_models").join(NAME),
            root.join("vae/ae.safetensors"),
        ),
    ]
    .into_iter()
    .find(|(dit, vae)| dit.is_file() && vae.is_file())
}
fn positions(n: usize, tile: usize) -> Vec<usize> {
    let last = n.saturating_sub(tile);
    (0..last).step_by(tile * 3 / 4).chain([last]).collect()
}

fn window(i: usize, first: bool, last: bool) -> f32 {
    if (i < SIZE / 2 && first) || (i >= SIZE / 2 && last) {
        1.
    } else {
        (std::f32::consts::PI * i as f32 / SIZE as f32)
            .sin()
            .powi(2)
    }
}

pub struct Model(*mut c_void, &'static Api);
impl Drop for Model {
    fn drop(&mut self) {
        unsafe { (self.1.sr_free)(self.0) }
    }
}
impl Model {
    pub fn open(folder: &Path) -> Result<Self> {
        let (dit, vae) = files(folder)
            .with_context(|| format!("Missing {NAME} or ae.safetensors in {}", folder.display()))?;

        let api = runtime()?;
        let mut ptr = std::ptr::null_mut();
        let bf16 = std::env::var("KANDINSKY_BF16").as_deref() == Ok("1");
        let windows: Vec<_> = (0..4)
            .flat_map(|edge| (0..SIZE).map(move |i| window(i, edge & 1 != 0, edge & 2 != 0)))
            .collect();
        checked(|e| unsafe { (api.sr_new)(e, &mut ptr, bf16.into(), windows.as_ptr()) })?;
        let model = Self(ptr, api);
        model.load(&dit)?;
        model.load(&vae)?;
        Ok(model)
    }

    fn load(&self, path: &Path) -> Result<()> {
        let file = std::fs::File::open(path)?;
        // Read-only checkpoint mapping. sr_load copies to GPU before returning.
        let map = unsafe { memmap2::Mmap::map(&file) }?;
        let tensors = SafeTensors::deserialize(&map).with_context(|| path.display().to_string())?;
        let mut items = tensors.tensors();
        items.sort_by_key(|(_, t)| t.data().as_ptr());
        for (key, t) in items {
            let dtype = match t.dtype() {
                Dtype::BF16 => 0,
                Dtype::F32 => 1,
                Dtype::F8_E4M3 => 2,
                Dtype::U8 if key.ends_with(".comfy_quant") => continue,
                other => anyhow::bail!("Unsupported {other:?} for {key}"),
            };
            let shape: Vec<i64> = t.shape().iter().map(|&v| v as i64).collect();
            let name = CString::new(key)?;
            checked(|e| unsafe {
                (self.1.sr_load)(
                    e,
                    self.0,
                    name.as_ptr(),
                    t.data().as_ptr(),
                    dtype,
                    shape.as_ptr(),
                    shape.len(),
                )
            })?;
        }
        Ok(())
    }

    pub fn upscale(
        &mut self,
        img: &RgbImage,
        factor: usize,
        check: impl Fn() -> Result<()>,
        mut progress: impl FnMut(usize, usize),
    ) -> Result<RgbImage> {
        check()?;
        ensure!(matches!(factor, 2 | 4));
        let (w, h) = (img.width() as usize, img.height() as usize);
        ensure!(w > 0 && h > 0);
        let (ow, oh) = (w * factor, h * factor);
        ensure!(ow <= u32::MAX as usize && oh <= u32::MAX as usize);
        let tile = SIZE / factor;
        let xs = positions(w, tile);
        let ys = positions(h, tile);
        let total = xs.len() * ys.len();
        let len = (ow * oh).checked_mul(3).context("Output too large")?;
        let mut output = Vec::new();
        output.try_reserve_exact(len)?;
        output.resize(len, 0u8);
        let mut input = vec![0; tile * tile * 3];
        for (j, &y) in ys.iter().enumerate() {
            for (i, &x) in xs.iter().enumerate() {
                for (k, pixel) in input.chunks_exact_mut(3).enumerate() {
                    let px = (x + k % tile).min(w - 1);
                    let py = (y + k / tile).min(h - 1);
                    pixel.copy_from_slice(&img.get_pixel(px as u32, py as u32).0);
                }
                // After the last column, no later tile touches rows before the next y.
                let flush = if i + 1 == xs.len() {
                    (ys.get(j + 1).copied().unwrap_or(h) - y) * factor
                } else {
                    0
                };
                let region = Tile {
                    width: ow as i64,
                    height: oh as i64,
                    x: (x * factor) as i64,
                    y: (y * factor) as i64,
                    flush: flush as i64,
                };
                let start = y * factor * ow * 3;
                let rows = &mut output[start..start + flush * ow * 3];
                check()?;
                checked(|e| unsafe {
                    (self.1.sr_run)(
                        e,
                        self.0,
                        input.as_ptr(),
                        rows.as_mut_ptr(),
                        factor as i32,
                        &region,
                    )
                })?;
                progress(j * xs.len() + i + 1, total);
            }
        }
        RgbImage::from_raw(ow as u32, oh as u32, output).context("Invalid output dimensions")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coverage_including_short_and_almost_coincident_edges() {
        for factor in [2, 4] {
            let tile = SIZE / factor;
            let step = tile * 3 / 4;
            assert_eq!(positions(tile + step, tile), [0, step]);
            assert_eq!(positions(tile + 2 * step, tile), [0, step, 2 * step]);
            for n in [
                1,
                tile - 1,
                tile,
                tile + 1,
                tile + step - 1,
                tile + step,
                tile + step + 1,
                tile + 2 * step,
                1201,
            ] {
                let starts = positions(n, tile);
                assert_eq!(starts[0], 0);
                assert_eq!(*starts.last().unwrap(), n.saturating_sub(tile));
                assert!(starts
                    .windows(2)
                    .all(|p| p[0] < p[1] && p[1] - p[0] <= tile * 3 / 4));
                let mut weights = vec![0.0; n * factor];
                for (j, &x) in starts.iter().enumerate() {
                    for (i, w) in weights[x * factor..].iter_mut().take(SIZE).enumerate() {
                        *w += window(i, j == 0, j + 1 == starts.len());
                    }
                }
                assert!(weights.iter().all(|&w| w.is_finite() && w > 0.0));
            }
        }
    }

    #[test]
    #[ignore = "requires both checkpoints and RTX 5090"]
    fn checkpoint_smoke() -> Result<()> {
        let folder = std::env::var_os("KANDINSKY_MODELS")
            .map(PathBuf::from)
            .unwrap_or(crate::model_folder::configured(
                &crate::model_folder::app_dir()?,
            )?);
        let mut model = Model::open(&folder)?;
        let input = RgbImage::from_fn(271, 179, |x, y| {
            image::Rgb([(x * 255 / 270) as u8, y as u8, 80])
        });
        for f in [2, 4] {
            let mut tiles = vec![];
            let output = model.upscale(&input, f, || Ok(()), |i, n| tiles.push((i, n)))?;
            assert_eq!(output.dimensions(), (271 * f as u32, 179 * f as u32));
            assert_eq!(
                tiles,
                if f == 2 {
                    vec![(1, 1)]
                } else {
                    vec![(1, 2), (2, 2)]
                }
            );
            let sample = |x, y| output.get_pixel(x * f as u32, y * f as u32).0;
            assert!(sample(240, 90)[0] > sample(20, 90)[0].saturating_add(120));
            assert!(sample(120, 155)[1] > sample(120, 20)[1].saturating_add(70));
        }
        // Three vertical tiles at 0, 192 and 193 exercise a four-row flush,
        // strip wraparound, and reuse after the previous horizontal image.
        let tall = RgbImage::from_fn(97, 449, |_, y| image::Rgb([80, (y * 255 / 448) as u8, 160]));
        let output = model.upscale(&tall, 4, || Ok(()), |_, _| {})?;
        assert_eq!(output.dimensions(), (388, 1796));
        for y in [20, 767, 768, 771, 772, 1023, 1024, 1775] {
            let [r, g, b] = output.get_pixel(190, y).0;
            assert!(b > r.saturating_add(30), "row {y}");
            assert!(g.abs_diff((y * 255 / 1796) as u8) < 40, "row {y}");
        }
        Ok(())
    }
}
pub const BACKEND: &str = "kandinsky_backend.dll";
pub const RUNTIME: &str = "kandinsky-runtime";
static API: std::sync::OnceLock<Api> = std::sync::OnceLock::new();

pub fn loaded() -> bool {
    API.get().is_some()
}

#[cfg(feature = "kandinsky")]
pub fn write_backend(dir: &Path) -> Result<()> {
    use std::io::Write;
    let bytes = include_bytes!(concat!(env!("OUT_DIR"), "/kandinsky_backend.dll"));
    let path = dir.join(BACKEND);
    if std::fs::read(&path).ok().as_deref() != Some(bytes.as_slice()) {
        let mut file = tempfile::NamedTempFile::new_in(dir)?;
        file.write_all(bytes)?;
        file.persist(path)?;
    }
    Ok(())
}

pub fn activate(dir: &Path) -> Result<()> {
    use libloading::os::windows::{
        Library, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32,
    };
    ensure!(!loaded(), "Restart before reinstalling LibTorch.");
    ensure!(
        dir.join("torch_cuda.dll").is_file(),
        "Use LibTorch > Install to enable Kandinsky."
    );
    #[cfg(feature = "kandinsky")]
    write_backend(dir)?;
    // The module owns all four function pointers and remains loaded for the process lifetime.
    unsafe {
        let library: libloading::Library = Library::load_with_flags(
            dir.join(BACKEND),
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
        .context("Cannot load CUDA backend. Check LibTorch and NVIDIA driver")?
        .into();
        let api = Api {
            sr_new: *library.get(b"sr_new")?,
            sr_free: *library.get(b"sr_free")?,
            sr_load: *library.get(b"sr_load")?,
            sr_run: *library.get(b"sr_run")?,
            _library: library,
        };
        API.set(api)
            .map_err(|_| anyhow::anyhow!("Already loaded"))?;
    }
    Ok(())
}

fn runtime() -> Result<&'static Api> {
    if !loaded() {
        let app = crate::model_folder::app_dir()?;
        let dir = app.join(RUNTIME);
        activate(if dir.is_dir() { &dir } else { &app })?;
    }
    Ok(API.get().unwrap())
}
