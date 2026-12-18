#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
slint::include_modules!();

use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use image::{DynamicImage, GenericImageView};
use image::codecs::png::{PngEncoder, CompressionType, FilterType};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
mod model_folder;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Value;
use half::f16;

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
    DirectML(ModelType),
    Cuda(kandinsky::Model),
}
enum ModelType {
    Onnx(Session),
}

impl ModelType {
    fn forward(&mut self, x: &Tensor, tile_size: usize) -> Result<Tensor> {
        match self {
            ModelType::Onnx(s) => {
                let device = x.device().clone();
                let (b, c, h, w) = x.dims4().map_err(anyhow::Error::msg)?;
                
                // This is now purely for non-tiled or simple cases if called directly.
                // tiling is handled at a higher level in process_image for better progress reporting.
                if h > tile_size || w > tile_size {
                    // Fallback to tiling without callback if called this way
                    Self::forward_tiled(x, s, tile_size, |_, _| {})
                } else {
                    println!("[ONNX] Standard inference. Shape: [{}, {}, {}, {}]", b, c, h, w);
                    
                    // Ensure dimensions are multiples of 32
                    let h_32 = (h + 31) / 32 * 32;
                    let w_32 = (w + 31) / 32 * 32;
                    
                    let x_padded = if h_32 > h || w_32 > w {
                        x.pad_with_zeros(2, 0, h_32 - h)?
                         .pad_with_zeros(3, 0, w_32 - w)?
                    } else {
                        x.clone()
                    };

                    let data = x_padded.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
                    let input_metas: Vec<(String, bool)> = s.inputs().iter().map(|i| {
                        (i.name().to_string(), format!("{:?}", i).contains("Float16"))
                    }).collect();

                    let mut input_feed = Vec::new();
                    for (name, is_fp16) in input_metas {
                        if name == "alpha" {
                            let alpha_val = Value::from_array((Vec::<i64>::new(), vec![1i64])).map_err(anyhow::Error::msg)?;
                            input_feed.push((name, alpha_val.into_dyn()));
                        } else {
                            if is_fp16 {
                                let data_f16: Vec<f16> = data.iter().map(|&f| f16::from_f32(f)).collect();
                                let input_val = Value::from_array(([b, c, h_32, w_32], data_f16)).map_err(anyhow::Error::msg)?;
                                input_feed.push((name, input_val.into_dyn()));
                            } else {
                                let input_val = Value::from_array(([b, c, h_32, w_32], data.clone())).map_err(anyhow::Error::msg)?;
                                input_feed.push((name, input_val.into_dyn()));
                            }
                        }
                    }

                    let start = std::time::Instant::now();
                    let outputs = s.run(input_feed.iter().map(|(k, v)| (k.as_str(), v)).collect::<Vec<_>>()).map_err(anyhow::Error::msg)?;
                    println!("[ONNX] Inference completed in {:?}", start.elapsed());
                    
                    let output_val = outputs.iter().next().map(|(_, v)| v).ok_or_else(|| anyhow::anyhow!("No outputs from model"))?;
                    
                    let (dims, output_vec) = if let Ok((dims, slice)) = output_val.try_extract_tensor::<f32>() {
                        (dims.iter().map(|&d| d as usize).collect::<Vec<_>>(), slice.to_vec())
                    } else if let Ok((dims, slice)) = output_val.try_extract_tensor::<f16>() {
                        (dims.iter().map(|&d| d as usize).collect::<Vec<_>>(), slice.iter().map(|&f| f.to_f32()).collect())
                    } else {
                        return Err(anyhow::anyhow!("Unsupported output type"));
                    };

                    let t_out = if dims.len() == 4 {
                        Tensor::from_vec(output_vec, (dims[0], dims[1], dims[2], dims[3]), &device).map_err(anyhow::Error::msg)?
                    } else if dims.len() == 3 {
                        Tensor::from_vec(output_vec, (1, dims[0], dims[1], dims[2]), &device).map_err(anyhow::Error::msg)?
                    } else {
                        return Err(anyhow::anyhow!("Unsupported output shape: {:?}", dims));
                    };

                    // Crop back to original scale
                    let scale = dims[2] / h_32;
                    if h_32 > h || w_32 > w {
                        Ok(t_out.narrow(2, 0, h * scale)?.narrow(3, 0, w * scale)?)
                    } else {
                        Ok(t_out)
                    }
                }
            }
        }
    }

    fn forward_tiled<F>(x: &Tensor, s: &mut Session, tile_size: usize, mut progress_cb: F) -> Result<Tensor> 
    where F: FnMut(usize, usize) {
        let start_all = std::time::Instant::now();
        let device = x.device().clone();
        let (b, c, h, w) = x.dims4().map_err(anyhow::Error::msg)?;
        let input_metas: Vec<(String, bool)> = s.inputs().iter().map(|i| {
            (i.name().to_string(), format!("{:?}", i).contains("Float16"))
        }).collect();
        
        // Settings for high quality tiling
        let pad = 32; // Overlap/Padding size to avoid edge artifacts. 32 is standard for high quality.
        let mut scale = 0;
        
        let mut row_tensors = Vec::new();
        
        let num_y_steps = (h + tile_size - 1) / tile_size;
        let num_x_steps = (w + tile_size - 1) / tile_size;
        let total_tiles = num_y_steps * num_x_steps;
        let mut tile_counter = 0;

        for y in (0..h).step_by(tile_size) {
            let mut col_tensors = Vec::new();
            for x_pos in (0..w).step_by(tile_size) {
                let th = (tile_size).min(h - y);
                let tw = (tile_size).min(w - x_pos);
                
                // Calculate padded coordinates
                let y1 = if y > pad { y - pad } else { 0 };
                let y2 = (y + th + pad).min(h);
                let x1 = if x_pos > pad { x_pos - pad } else { 0 };
                let x2 = (x_pos + tw + pad).min(w);
                
                let p_th = y2 - y1;
                let p_tw = x2 - x1;
                
                // Ensure tile dimensions are multiples of 32
                let p_th_32 = (p_th + 31) / 32 * 32;
                let p_tw_32 = (p_tw + 31) / 32 * 32;

                let tile = x.narrow(2, y1, p_th)?.narrow(3, x1, p_tw)?;
                
                // Pad if necessary
                let tile = if p_th_32 > p_th || p_tw_32 > p_tw {
                    tile.pad_with_zeros(2, 0, p_th_32 - p_th)?
                        .pad_with_zeros(3, 0, p_tw_32 - p_tw)?
                } else {
                    tile
                };

                let data = tile.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
                
                let mut input_feed = Vec::new();
                for (name, is_fp16) in input_metas.iter() {
                    if name == "alpha" {
                        let alpha_val = Value::from_array((Vec::<i64>::new(), vec![1i64])).map_err(anyhow::Error::msg)?;
                        input_feed.push((name.clone(), alpha_val.into_dyn()));
                    } else {
                        if *is_fp16 {
                            let data_f16: Vec<f16> = data.iter().map(|&f| f16::from_f32(f)).collect();
                            let input_val = Value::from_array(([b, c, p_th_32, p_tw_32], data_f16)).map_err(anyhow::Error::msg)?;
                            input_feed.push((name.clone(), input_val.into_dyn()));
                        } else {
                            let input_val = Value::from_array(([b, c, p_th_32, p_tw_32], data.clone())).map_err(anyhow::Error::msg)?;
                            input_feed.push((name.clone(), input_val.into_dyn()));
                        }
                    }
                }

                let start_tile = std::time::Instant::now();
                let outputs = s.run(input_feed.iter().map(|(k, v)| (k.as_str(), v)).collect::<Vec<_>>()).map_err(anyhow::Error::msg)?;
                let tile_time = start_tile.elapsed();
                
                let output_val = outputs.iter().next().map(|(_, v)| v).ok_or_else(|| anyhow::anyhow!("No outputs from model"))?;
                
                let (dims, output_vec) = if let Ok((dims, slice)) = output_val.try_extract_tensor::<f32>() {
                    (dims.iter().map(|&d| d as usize).collect::<Vec<_>>(), slice.to_vec())
                } else if let Ok((dims, slice)) = output_val.try_extract_tensor::<f16>() {
                    (dims.iter().map(|&d| d as usize).collect::<Vec<_>>(), slice.iter().map(|&f| f.to_f32()).collect())
                } else {
                    return Err(anyhow::anyhow!("Unsupported output type"));
                };
                
                let out_h = dims[2];
                let out_w = dims[3];
                
                if scale == 0 {
                    scale = out_h / p_th;
                    println!("[Tiling] Detected scale factor: {}", scale);
                }
                
                let t_out = Tensor::from_vec(output_vec, (dims[0], dims[1], out_h, out_w), &device).map_err(anyhow::Error::msg)?;
                
                // Crop out the padding from the upscaled tile
                let crop_y = (y - y1) * scale;
                let crop_x = (x_pos - x1) * scale;
                let crop_h = th * scale;
                let crop_w = tw * scale;
                
                let t_cropped = t_out.narrow(2, crop_y, crop_h)?.narrow(3, crop_x, crop_w)?;
                
                println!("[Tiling] Tile at ({}, {}) processed in {:?}. (Padded: {}x{} -> {}x{}, Cropped: {}x{})", x_pos, y, tile_time, p_tw, p_th, out_w, out_h, crop_w, crop_h);
                col_tensors.push(t_cropped);
                tile_counter += 1;
                progress_cb(tile_counter, total_tiles);
            }
            let row = Tensor::cat(&col_tensors, 3).map_err(anyhow::Error::msg)?;
            row_tensors.push(row);
        }
        
        let final_tensor = Tensor::cat(&row_tensors, 2).map_err(anyhow::Error::msg)?;
        println!("[Tiling] Total tiling inference and assembly completed in {:?}", start_all.elapsed());
        Ok(final_tensor)
    }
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

            timing::start(&ui, "Loading model...");

            let ui_thread = ui_weak.clone();
            std::thread::spawn(move || {
                println!("Initializing processing thread...");
                let device = Device::Cpu;

                let session_res: Result<Backend> = (|| {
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
                    Ok(Backend::DirectML(ModelType::Onnx(s)))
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
                    let filename = p.file_name().unwrap_or_default().to_string_lossy();
                    let status = format!("Processing {} ({} / {}) - Inference start...", filename, i + 1, total);
                    update_status(&ui_thread, status.clone(), i as f32 / total as f32);

                    match process_image(p, &mut model, &device, &scale_setting, &tile_setting, &output_folder_setting, &ui_thread, i, total) {
                        Ok(out_p) => {
                            let done_msg = format!("Finished processing {}!", filename);
                            update_status(&ui_thread, done_msg.clone(), (i + 1) as f32 / total as f32);
                            let _ = slint::invoke_from_event_loop({
                                let ui_weak = ui_thread.clone();
                                move || {
                                    if let Some(ui) = ui_weak.upgrade() {
                                        if let Ok(img) = slint::Image::load_from_path(&out_p) {
                                            ui.set_preview_image(img);
                                            ui.set_has_image(true);
                                        }
                                    }
                                }
                            });
                        }
                        Err(e) => {
                            failed = true;
                            let err_msg = format!("Process Error: {}", e);
                            update_status(&ui_thread, err_msg, i as f32 / total as f32);
                        }
                    }
                }

                if !failed { update_status(&ui_thread, "Processing completed!".into(), 1.0); }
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
    device: &Device, 
    scale_setting: &str, 
    tile_setting: &str,
    output_folder_setting: &str,
    ui_thread: &slint::Weak<MainWindow>,
    file_idx: usize,
    total_files: usize
) -> Result<PathBuf> {
    let filename = path.file_name().unwrap_or_default().to_string_lossy().to_string();
    let start_msg = format!("[Process] Loading image: {:?}", path);
    println!("{}", start_msg);
    let img = image::ImageReader::open(path)?
        .with_guessed_format()?
        .decode()?;
    let (w, h) = img.dimensions();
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
            let result = model.upscale(&img_rgb, factor, |i, n| {
                update_status(ui_thread, format!("Kandinsky {} - tile {}/{}", filename, i, n),
                    inference_progress(file_idx, total_files, i, n));
            })?;

            DynamicImage::ImageRgb8(result)
        }
        Backend::DirectML(model) => {
            run_onnx(img_rgb, model, device, tile_setting, filename.clone(), ui_thread, file_idx, total_files)?
        }
    };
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

    let stem = path.file_stem().unwrap().to_string_lossy();
    let out_path = if output_folder_setting.is_empty() {
        path.with_file_name(format!("{}_upscaled.png", stem))
    } else {
        let mut p = PathBuf::from(output_folder_setting);
        p.push(format!("{}_upscaled.png", stem));
        p
    };
    
    // Fast PNG saving: Use 'Fast' compression and 'NoFilter' to significantly reduce CPU time.
    let file = std::fs::File::create(&out_path)?;
    let writer = std::io::BufWriter::new(file);
    let encoder = PngEncoder::new_with_quality(
        writer,
        CompressionType::Fast,
        FilterType::NoFilter
    );
    out_img.write_with_encoder(encoder)?;
    println!("[Process] Image saving and post-processing took {:?}", start_save.elapsed());
    Ok(out_path)
}

fn run_onnx(
    img_rgb: image::RgbImage, model: &mut ModelType, device: &Device, tile_setting: &str,
    filename: String, ui_thread: &slint::Weak<MainWindow>, file_idx: usize, total_files: usize,
) -> Result<DynamicImage> {
    let (w, h) = img_rgb.dimensions();
    let data = img_rgb.into_raw();

    let norm_msg = "[Process] Normalizing tensor...".to_string();
    println!("{}", norm_msg);
    // Normalize to [0, 1]
    let tensor = Tensor::from_vec(data, (h as usize, w as usize, 3), device)?
        .permute((2, 0, 1))?
        .to_dtype(DType::F32)?
        .affine(1.0 / 255.0, 0.0)?
        .unsqueeze(0)?;

    let fw_msg = "[Process] Starting model forward pass...".to_string();
    println!("{}", fw_msg);

    // Parse tile size
    let tile_size = if tile_setting.contains("256") { 256 } else { 512 };

    // Inference (with progress reporting)
    let output = match model {
        ModelType::Onnx(s) => {
            let (_b, _c, h_in, w_in) = tensor.dims4().map_err(anyhow::Error::msg)?;
            if h_in > tile_size || w_in > tile_size {
                println!("[ONNX] Large image detected ({}x{}), using tiling (size {})...", w_in, h_in, tile_size);

                let ui_thread_clone = ui_thread.clone();
                let fname_clone = filename.clone();
                let progress_callback = move |tile_idx: usize, total_tiles: usize| {
                    let total_progress = inference_progress(file_idx, total_files, tile_idx, total_tiles);

                    let status = format!("Processing {} ({} / {}) - Tile {}/{}", fname_clone, file_idx + 1, total_files, tile_idx, total_tiles);
                    update_status(&ui_thread_clone, status, total_progress);
                };

                ModelType::forward_tiled(&tensor, s, tile_size, progress_callback)?
            } else {
                model.forward(&tensor, tile_size)?
            }
        }
    };

    let fw_end_msg = "[Process] Forward pass completed.".to_string();
    println!("{}", fw_end_msg);

    // Denormalize
    let dnorm_msg = "[Process] Denormalizing output...".to_string();
    println!("{}", dnorm_msg);

    let start_dnorm = std::time::Instant::now();
    // Move to CPU first and then do operations if needed, or keep on GPU as much as possible
    // For large images, doing affine(255.0) on GPU is faster.
    let output = output.squeeze(0)?.clamp(0.0, 1.0)?.affine(255.0, 0.0)?.to_dtype(DType::U8)?;
    let output = output.permute((1, 2, 0))?.to_device(&Device::Cpu)?;
    let (oh, ow, _) = output.dims3()?;
    let output_data = output.flatten_all()?.to_vec1::<u8>()?;
    println!("[Process] Denormalization and CPU sync took {:?}", start_dnorm.elapsed()); // Changed start_tile to start_dnorm

    let save_msg = format!("[Process] Saving output: {}x{}", ow, oh);
    println!("{}", save_msg);


    Ok(DynamicImage::ImageRgb8(
        image::RgbImage::from_raw(ow as u32, oh as u32, output_data)
            .ok_or_else(|| anyhow::anyhow!("Failed to create output image"))?
    ))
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
                ui.set_is_processing(false);
                ui.invoke_refresh_time();
            }
        }
    });
}
