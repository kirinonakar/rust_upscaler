#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
slint::include_modules!();

use anyhow::Result;
mod onnx;
use image::{DynamicImage, GenericImageView};
use image::codecs::png::{PngEncoder, CompressionType, FilterType};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, atomic::{AtomicBool, Ordering}};

#[derive(Default)]
struct StopFlag(AtomicBool);

impl StopFlag {
    fn check(&self) -> Result<()> {
        anyhow::ensure!(!self.0.load(Ordering::Relaxed), "Stopped");
        Ok(())
    }
}
mod model_folder;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use std::io::Write;

use std::panic;

// --- Slint HWND and Hooking (Windows only) ---
static APP_WINDOW_HANDLE: OnceLock<slint::Weak<MainWindow>> = OnceLock::new();
#[cfg(target_os = "windows")]
static mut ORIGINAL_WNDPROC: Option<isize> = None;

#[cfg(target_os = "windows")]
use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
#[cfg(target_os = "windows")]
use windows_sys::Win32::UI::WindowsAndMessaging::{WNDPROC, CallWindowProcW, SetWindowLongPtrW, GWLP_WNDPROC, WM_DROPFILES};
#[cfg(target_os = "windows")]
use windows_sys::Win32::UI::Shell::{DragQueryFileW, DragFinish, DragAcceptFiles};

#[cfg(target_os = "windows")]
unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if msg == WM_DROPFILES {
        let hdrop = wparam as windows_sys::Win32::UI::Shell::HDROP;
        let mut path_buf = [0u16; 1024];
        let count = DragQueryFileW(hdrop, 0xFFFFFFFF, std::ptr::null_mut(), 0);
        let mut paths = Vec::new();
        for i in 0..count {
            let len = DragQueryFileW(hdrop, i, path_buf.as_mut_ptr(), 1024);
            if len > 0 {
                paths.push(String::from_utf16_lossy(&path_buf[..len as usize]));
            }
        }
        if !paths.is_empty() {
            let paths_str = paths.join("|");
            if let Some(weak) = APP_WINDOW_HANDLE.get() {
                let weak_clone = weak.clone();
                let _ = slint::invoke_from_event_loop(move || {
                    if let Some(ui) = weak_clone.upgrade() {
                        ui.invoke_files_dropped(slint::SharedString::from(paths_str.as_str()));
                    }
                });
            }
        }
        DragFinish(hdrop);
        return 0;
    }
        if let Some(orig) = ORIGINAL_WNDPROC {
            CallWindowProcW(core::mem::transmute::<isize, WNDPROC>(orig), hwnd, msg, wparam, lparam)
        } else {
            windows_sys::Win32::UI::WindowsAndMessaging::DefWindowProcW(hwnd, msg, wparam, lparam)
        }
}

mod kandinsky;
mod installer;
mod timing;

enum Backend {
    DirectML(Session),
    Cuda(kandinsky::Model),
}

fn get_image_files(dir: &Path, paths: &mut Vec<PathBuf>) {
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                get_image_files(&path, paths);
            } else if let Some(ext) = path.extension().and_then(|e| e.to_str()).map(|e| e.to_lowercase()) {
                if ["png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"].contains(&ext.as_str()) {
                    paths.push(path);
                }
            }
        }
    }
}

// --- Main Application ---

fn refresh_models(ui: &MainWindow, app: &Path, folder: &Path) {
    let default = folder == app.join("models");
    ui.set_model_folder(folder.to_string_lossy().as_ref().into());
    ui.set_default_models(default);
    let result = (|| -> Result<Vec<String>> {
        if default && !folder.exists() {
            std::fs::create_dir_all(folder)?;
        }
        model_folder::scan(folder)
    })();
    let (mut names, status) = match result {
        Ok(names) if !names.is_empty() => (names, "Drag and Drop Image here or Select File".to_string()),
        Ok(_) => (vec![], "No compatible models found. Choose a model folder.".to_string()),
        Err(e) => (vec![], format!("Cannot read model folder: {e}")),
    };
    if names.is_empty() {
        names.push("No models found".into());
    }
    let items: Vec<slint::SharedString> = names.into_iter().map(Into::into).collect();
    ui.set_selected_model_index(0);
    ui.set_models(std::rc::Rc::new(slint::VecModel::from(items)).into());
    ui.set_status_text(status.into());
}

fn main() -> Result<()> {
    panic::set_hook(Box::new(|info| {
        let msg = format!("PANIC: {:?}", info);
        eprintln!("{}", msg);
    }));

    let ui = MainWindow::new()?;
    let ui_weak = ui.as_weak();
    APP_WINDOW_HANDLE.set(ui_weak.clone()).ok();

    #[cfg(target_os = "windows")]
    ui.on_open_repository({
        let weak = ui.as_weak();
        move |url| {
            use std::ptr::{null, null_mut};
            use windows_sys::Win32::UI::{Shell::ShellExecuteW, WindowsAndMessaging::SW_SHOWNORMAL};
            let url: Vec<u16> = url.encode_utf16().chain([0]).collect();
            // The URL comes from the fixed link in the About popup.
            let result = unsafe {
                ShellExecuteW(null_mut(), null(), url.as_ptr(), null(), null(), SW_SHOWNORMAL)
            };
            if result as isize <= 32 {
                if let Some(ui) = weak.upgrade() {
                    ui.set_status_text("Could not open the GitHub page in your browser.".into());
                }
            }
        }
    });

    let app = model_folder::app_dir()?;
    timing::connect(&ui);
    installer::connect(&ui);
    match model_folder::configured(&app) {
        Ok(folder) => refresh_models(&ui, &app, &folder),
        Err(e) => {
            refresh_models(&ui, &app, &app.join("models"));
            ui.set_status_text(format!("Using default model folder: {e}").into());
        }
    }
    ui.on_select_model_folder({
        let weak = ui.as_weak();
        move |reset| {
            let Some(ui) = weak.upgrade() else { return };
            if ui.get_is_processing() { return; }
            let folder = if reset {
                app.join("models")
            } else {
                let current = PathBuf::from(ui.get_model_folder().as_str());
                let picker = rfd::FileDialog::new().set_title("Select model folder");
                let picker = if current.is_dir() { picker.set_directory(current) } else { picker };
                let Some(path) = picker.pick_folder() else { return };
                path
            };
            refresh_models(&ui, &app, &folder);
            if let Err(e) = model_folder::save(&app, &folder) {
                ui.set_status_text(format!("Folder changed for this session only: {e}").into());
            }
        }
    });
    let stop = Arc::new(StopFlag::default());
    ui.on_stop({
        let ui_weak = ui_weak.clone();
        let stop = stop.clone();
        move || {
            let ui = ui_weak.unwrap();
            if ui.get_converting() && !ui.get_stopping() {
                stop.0.store(true, Ordering::Relaxed);
                ui.set_stopping(true);
                ui.set_status_text("Stopping...".into());
            }
        }
    });

    // 2. Handle files dropped
    ui.on_files_dropped({
        let ui_weak = ui_weak.clone();
        move |path| {
            let ui = ui_weak.unwrap();
            if ui.get_is_processing() { return; }
            let model_name = ui.get_selected_model().to_string();
            let folder = PathBuf::from(ui.get_model_folder().as_str());
            let scale_setting = ui.get_selected_scale().to_string();
            let tile_setting = ui.get_selected_tile().to_string();
            let output_folder_setting = ui.get_output_folder().to_string();

            if model_name == "No models found" {
                ui.set_status_text("No compatible models found".into());
                return;
            }

            let mut paths = Vec::new();
            if path.is_empty() {
                if let Some(files) = rfd::FileDialog::new()
                    .add_filter("Image", &["png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"])
                    .pick_files() {
                    paths.extend(files);
                }
            } else {
                for p_str in path.split('|') {
                    let p = PathBuf::from(p_str);
                    if p.is_dir() {
                        get_image_files(&p, &mut paths);
                    } else if let Some(ext) = p.extension().and_then(|e| e.to_str()).map(|e| e.to_lowercase()) {
                        if ["png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"].contains(&ext.as_str()) {
                            paths.push(p);
                        }
                    } else {
                        paths.push(p);
                    }
                }
            }

            if paths.is_empty() { return; }

            let stop = stop.clone();
            stop.0.store(false, Ordering::Relaxed);
            ui.set_converting(true);
            timing::start(&ui, "Loading model...");

            let ui_thread = ui_weak.clone();
            std::thread::spawn(move || {
                println!("Initializing processing thread...");

                let session_res: Result<Backend> = (|| {
                    stop.check()?;
                    if model_name == kandinsky::NAME {
                        update_status(&ui_thread, "Loading Kandinsky FP8 + AE on CUDA...".into(), 0.0);
                        return kandinsky::Model::open(&folder).map(Backend::Cuda);
                    }
                    use ort::execution_providers::DirectMLExecutionProvider;
                    
                    println!("[ONNX] Attempting to build DirectML environment...");
                    let builder = Session::builder().map_err(anyhow::Error::msg)?
                        .with_optimization_level(GraphOptimizationLevel::Level3).map_err(anyhow::Error::msg)?
                        .with_execution_providers([DirectMLExecutionProvider::default()
                            .with_device_id(0)
                            .build()])
                        .map_err(|e| anyhow::anyhow!("DirectML Initialization Failed: {}", e))?;
                    
                    println!("[ONNX] Builder accepted DirectML. Committing file...");
                    let s = builder.commit_from_file(folder.join(&model_name)).map_err(anyhow::Error::msg)?;
                    println!("[ONNX] Session committed. Model loaded.");
                    Ok(Backend::DirectML(s))
                })();
                
                let mut model = match session_res {
                    Ok(s) => s,
                    Err(e) => {
                        let err_msg = format!("Model Load Error: {}", e);
                        update_status(&ui_thread, err_msg, 0.0);
                        finalize(&ui_thread);
                        return;
                    }
                };

                let _ = ui_thread.upgrade_in_event_loop(|ui| ui.invoke_model_ready());
                let mut failed = false;
                let total = paths.len();

                for (i, p) in paths.iter().enumerate() {
                    if stop.check().is_err() { break; }
                    let filename = p.file_name().unwrap_or_default().to_string_lossy();
                    let status = format!("Processing {} ({} / {}) - Inference start...", filename, i + 1, total);
                    update_status(&ui_thread, status.clone(), i as f32 / total as f32);

                    match process_image(p, &mut model, &scale_setting, &tile_setting, &output_folder_setting, &ui_thread, i, total, &stop) {
                        Ok(preview) => {
                            let done_msg = format!("Finished processing {}!", filename);
                            update_status(&ui_thread, done_msg.clone(), (i + 1) as f32 / total as f32);
                            let _ = ui_thread.upgrade_in_event_loop(move |ui| {
                                ui.set_preview_image(slint::Image::from_rgb8(preview));
                                ui.set_has_image(true);
                            });
                        }
                        Err(e) => {
                            if stop.check().is_err() { break; }
                            failed = true;
                            let err_msg = format!("Process Error: {}", e);
                            update_status(&ui_thread, err_msg, i as f32 / total as f32);
                        }
                    }
                }

                drop(model);
                if !failed && stop.check().is_ok() { update_status(&ui_thread, "Processing completed!".into(), 1.0); }
                finalize(&ui_thread);
            });
        }
    });

    // 3. Setup Windows Drag & Drop (Optional/Support)
    #[cfg(target_os = "windows")]
    {
        let ui_handle = ui_weak.clone();
        slint::Timer::single_shot(std::time::Duration::from_millis(500), move || {
            if let Some(ui) = ui_handle.upgrade() {
                use raw_window_handle::{HasWindowHandle, RawWindowHandle};
                if let Ok(handle) = ui.window().window_handle().window_handle() {
                    if let RawWindowHandle::Win32(h) = handle.as_raw() {
                        let hwnd = h.hwnd.get() as HWND;
                        unsafe {
                            // Revoke Slint's default drag drop to use our own hook
                            windows_sys::Win32::System::Ole::RevokeDragDrop(hwnd);
                            DragAcceptFiles(hwnd, 1);
                            let prev = SetWindowLongPtrW(hwnd, GWLP_WNDPROC, wnd_proc as *const () as isize);
                            if prev != 0 {
                                ORIGINAL_WNDPROC = Some(prev);
                            }
                        }
                    }
                }
            }
        });
    }

    ui.on_select_output_folder({
        let ui_weak = ui_weak.clone();
        move || {
            if let Some(folder) = rfd::FileDialog::new().pick_folder() {
                if let Some(ui) = ui_weak.upgrade() {
                    ui.set_output_folder(slint::SharedString::from(folder.to_string_lossy().into_owned()));
                }
            }
        }
    });

    ui.run()?;
    Ok(())
}

fn inference_progress(file: usize, files: usize, completed: usize, tiles: usize) -> f32 {
    // Reserve the last 5% of each file for resizing and saving.
    (file as f32 + 0.95 * completed as f32 / tiles as f32) / files as f32
}

fn process_image(
    path: &Path, 
    backend: &mut Backend,
    scale_setting: &str, 
    tile_setting: &str,
    output_folder_setting: &str,
    ui_thread: &slint::Weak<MainWindow>,
    file_idx: usize,
    total_files: usize,
    stop: &StopFlag,
) -> Result<slint::SharedPixelBuffer<slint::Rgb8Pixel>> {
    let filename = path.file_name().unwrap_or_default().to_string_lossy().to_string();
    let start_msg = format!("[Process] Loading image: {:?}", path);
    println!("{}", start_msg);
    let img = image::ImageReader::open(path)?
        .with_guessed_format()?
        .decode()?;
    let (w, h) = img.dimensions();
    stop.check()?;
    let img_rgb = img.into_rgb8();

    let mut out_img = match backend {
        Backend::Cuda(model) => {
            let factor = match scale_setting {
                "x2" => 2,
                "x3" | "x4" => 4,
                other => {
                    let mp = other.split('M').next().unwrap_or("").parse::<u64>()?;
                    if mp * 1_000_000 <= 4 * w as u64 * h as u64 { 2 } else { 4 }
                }
            };
            let result = model.upscale(&img_rgb, factor, || stop.check(), |i, n| {
                update_status(ui_thread, format!("Kandinsky {} - tile {}/{}", filename, i, n),
                    inference_progress(file_idx, total_files, i, n));
            })?;

            DynamicImage::ImageRgb8(result)
        }
        Backend::DirectML(model) => {
            let size = if tile_setting.contains("256") { 256 } else { 512 };
            DynamicImage::ImageRgb8(onnx::upscale(&img_rgb, model, size, || stop.check(), |i, n| {
                update_status(ui_thread, format!("Processing {filename} - Tile {i}/{n}"),
                    inference_progress(file_idx, total_files, i, n));
            })?)
        }
    };
    drop(img_rgb);
    stop.check()?;
    update_status(ui_thread, format!("Saving {filename}..."),
        inference_progress(file_idx, total_files, 1, 1));
    let start_save = std::time::Instant::now();
    let (ow, oh) = out_img.dimensions();
    // Scaling logic (Final resizing if target is pixels or x2/x3)

    let (target_w, target_h) = match scale_setting {
        "x2" => (w * 2, h * 2),
        "x3" => (w * 3, h * 3),
        "x4" => (ow as u32, oh as u32),
        "1M Pixels" => calculate_size(w, h, 1_000_000),
        "2M Pixels" => calculate_size(w, h, 2_000_000),
        "3M Pixels" => calculate_size(w, h, 3_000_000),
        "4M Pixels" => calculate_size(w, h, 4_000_000),
        "5M Pixels" => calculate_size(w, h, 5_000_000),
        "6M Pixels" => calculate_size(w, h, 6_000_000),
        _ => (ow as u32, oh as u32),
    };

    if target_w != ow as u32 || target_h != oh as u32 {
        out_img = out_img.resize_exact(target_w, target_h, image::imageops::FilterType::Lanczos3);
    }

    stop.check()?;
    let out_path = save_output(&out_img, path, output_folder_setting, stop)?;
    println!("[Process] Saved {out_path:?} in {:?}", start_save.elapsed());
    Ok(preview(&out_img))
}

fn preview(img: &DynamicImage) -> slint::SharedPixelBuffer<slint::Rgb8Pixel> {
    let small;
    let source = if img.width().max(img.height()) > 1024 {
        small = img.thumbnail(1024, 1024);
        &small
    } else {
        img
    };
    slint::SharedPixelBuffer::clone_from_slice(source.as_bytes(), source.width(), source.height())
}

fn save_output(img: &DynamicImage, input: &Path, folder: &str, stop: &StopFlag) -> Result<PathBuf> {
    let dir = if folder.is_empty() {
        input.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."))
    } else {
        Path::new(folder)
    };
    let stem = input.file_stem().unwrap_or_default().to_string_lossy();
    let mut temp = tempfile::NamedTempFile::new_in(dir)?;
    {
        let mut writer = std::io::BufWriter::new(temp.as_file_mut());
        img.write_with_encoder(PngEncoder::new_with_quality(
            &mut writer, CompressionType::Fast, FilterType::NoFilter,
        ))?;
        writer.flush()?;
    }
    // Publish only complete files, even if another worker chooses the same name.
    let mut index = 1u64;
    loop {
        stop.check()?;
        let suffix = if index == 1 { String::new() } else { format!("_{index}") };
        let dest = dir.join(format!("{stem}_upscaled{suffix}.png"));
        match temp.persist_noclobber(&dest) {
            Ok(_) => return Ok(dest),
            Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => {
                temp = e.file;
                index += 1;
            }
            Err(e) => return Err(e.error.into()),
        }
    }
}

fn calculate_size(w: u32, h: u32, target_pixels: u32) -> (u32, u32) {
    let aspect = w as f64 / h as f64;
    let new_h = (target_pixels as f64 / aspect).sqrt();
    let new_w = new_h * aspect;
    (new_w as u32, new_h as u32)
}

fn update_status(ui_weak: &slint::Weak<MainWindow>, text: String, progress: f32) {
    let _ = slint::invoke_from_event_loop({
        let ui_weak = ui_weak.clone();
        move || {
            if let Some(ui) = ui_weak.upgrade() {
                if ui.get_stopping() { return; }
                ui.set_status_text(text.into());
                ui.set_progress(progress);
                ui.invoke_refresh_time();
            }
        }
    });
}

fn finalize(ui_weak: &slint::Weak<MainWindow>) {
    let _ = slint::invoke_from_event_loop({
        let ui_weak = ui_weak.clone();
        move || {
            if let Some(ui) = ui_weak.upgrade() {
                if ui.get_stopping() {
                    ui.set_status_text("Stopped".into());
                    ui.set_stopping(false);
                }
                ui.set_converting(false);
                ui.set_is_processing(false);
                ui.invoke_refresh_time();
            }
        }
    });
}

#[cfg(test)]
mod output_tests {
    use super::*;

    #[test]
    fn save_preserves_existing_and_duplicate_names() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let folder = dir.path().to_str().unwrap();
        let existing = dir.path().join("a_upscaled.png");
        std::fs::write(&existing, b"existing")?;
        let img = DynamicImage::new_rgb8(3, 2);
        for (name, suffix) in [("one/a.jpg", 2), ("two/a.png", 3)] {
            let path = save_output(&img, Path::new(name), folder, &StopFlag::default())?;
            assert_eq!(path, dir.path().join(format!("a_upscaled_{suffix}.png")));
            assert_eq!(image::open(path)?.dimensions(), (3, 2));
        }
        assert_eq!(std::fs::read(existing)?, b"existing");
        Ok(())
    }

    #[test]
    fn stopped_save_discards_temporary_file() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let stop = StopFlag(AtomicBool::new(true));
        let img = DynamicImage::new_rgb8(3, 2);
        let err = save_output(&img, Path::new("test.png"), dir.path().to_str().unwrap(), &stop).unwrap_err();
        assert_eq!(err.to_string(), "Stopped");
        assert_eq!(dir.path().read_dir()?.count(), 0);
        Ok(())
    }

    #[test]
    fn preview_fits_without_enlarging() {
        for (w, h, expected) in [(4096, 1024, (1024, 256)), (10, 30, (10, 30))] {
            let buf = preview(&DynamicImage::new_rgb8(w, h));
            assert_eq!((buf.width(), buf.height()), expected);
        }
    }
}
