use crate::{finalize, kandinsky, model_folder, refresh_models, update_status, MainWindow};
use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};
use slint::ComponentHandle;
use std::{
    fs, io,
    os::windows::process::CommandExt,
    path::{Path, PathBuf},
    process::Command,
};

const URL: &str =
    "https://download-r2.pytorch.org/whl/cu130/torch-2.14.1%2Bcu130-cp312-cp312-win_amd64.whl";
const HASH: &str = "0a09031e93632d14ef49553acd6211ece3ae9cdc0969a369b8c24e3cc4d15be9";

pub fn connect(ui: &MainWindow) {
    let weak = ui.as_weak();
    ui.on_install_libtorch(move |online| {
        let Some(ui) = weak.upgrade() else {return};
        if ui.get_is_processing() {return}
        if kandinsky::loaded() {
            ui.set_status_text("LibTorch is loaded. Restart the app before reinstalling.".into());
            return;
        }
        let source = if online {
            let answer = rfd::MessageDialog::new()
                .set_title("Install LibTorch for Kandinsky")
                .set_description("Download PyTorch 2.14.1 + CUDA 13.0 from pytorch.org? Allow 6 GB of free space beside the app. Model files are separate.")
                .set_buttons(rfd::MessageButtons::OkCancel).show();
            if answer != rfd::MessageDialogResult::Ok {
                return;
            }
            None
        } else {
            let Some(folder) = rfd::FileDialog::new()
                .set_title("Select a trusted LibTorch 2.14.1+cu130 or torch/lib folder")
                .pick_folder() else {return};
            Some(folder)
        };
        crate::timing::start(&ui, "Preparing LibTorch installation...");
        let weak = weak.clone();
        std::thread::spawn(move || {
            let result = model_folder::app_dir().and_then(|app| {
                install(&app, source.as_deref(), |s,p| update_status(&weak,s,p))?;
                Ok(app)
            });
            let _ = weak.upgrade_in_event_loop(move |ui| match result {
                Ok(app) => {
                    let folder = PathBuf::from(ui.get_model_folder().as_str());
                    refresh_models(&ui,&app,&folder);
                    ui.set_status_text("LibTorch installed. Select the Kandinsky FP8 and AE model folder.".into());
                }
                Err(e) => ui.set_status_text(format!("LibTorch installation failed: {e:#}").into()),
            });
            finalize(&weak);
        });
    });
}

fn runtime_dll(name: &str) -> bool {
    name.to_ascii_lowercase().ends_with(".dll")
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        && !["torch_python.dll", "shm.dll", kandinsky::BACKEND]
            .iter()
            .any(|s| name.eq_ignore_ascii_case(s))
}

fn extract(path: &Path, dir: &Path, report: &impl Fn(String, f32)) -> Result<()> {
    report("Checking SHA-256...".into(), 0.55);
    let mut hash = Sha256::new();
    io::copy(&mut fs::File::open(path)?, &mut hash)?;
    ensure!(
        format!("{:x}", hash.finalize()) == HASH,
        "Package checksum mismatch"
    );
    let mut zip = zip::ZipArchive::new(fs::File::open(path)?)?;
    let names: Vec<_> = zip
        .file_names()
        .filter_map(|s| s.strip_prefix("torch/lib/"))
        .filter(|s| runtime_dll(s))
        .map(str::to_owned)
        .collect();
    for (i, name) in names.iter().enumerate() {
        report(
            format!("Extracting {name}"),
            0.6 + 0.35 * i as f32 / names.len() as f32,
        );
        io::copy(
            &mut zip.by_name(&format!("torch/lib/{name}"))?,
            &mut fs::File::create(dir.join(name))?,
        )?;
    }
    Ok(())
}

fn install(app: &Path, source: Option<&Path>, report: impl Fn(String, f32)) -> Result<()> {
    let lock = fs::File::options()
        .write(true)
        .create(true)
        .truncate(false)
        .open(app.join("kandinsky-install.lock"))
        .context("Cannot write to application folder")?;
    lock.try_lock()
        .context("Another installation is in progress")?;
    let work = tempfile::tempdir_in(app).context("Cannot write to application folder")?;
    let dir = work.path().join("new");
    fs::create_dir(&dir)?;
    #[cfg(not(feature = "kandinsky"))]
    {
        let backend = [app.to_owned(), app.join(kandinsky::RUNTIME)]
            .into_iter()
            .chain(source.map(Path::to_owned))
            .map(|p| p.join(kandinsky::BACKEND))
            .find(|p| p.is_file())
            .context("This build needs kandinsky_backend.dll. Use the Kandinsky edition.")?;
        fs::copy(backend, dir.join(kandinsky::BACKEND))?;
    }
    if let Some(root) = source {
        let lib = [
            root.to_owned(),
            root.join("lib"),
            root.join("python_embeded/Lib/site-packages/torch/lib"),
        ]
        .into_iter()
        .find(|p| p.join("torch_cuda.dll").is_file())
        .context("No CUDA LibTorch found in folder")?;
        let files = fs::read_dir(lib)?.collect::<io::Result<Vec<_>>>()?;
        for (i, file) in files.iter().enumerate() {
            let name = file.file_name();
            if runtime_dll(&name.to_string_lossy()) {
                report(
                    format!("Copying {}", name.to_string_lossy()),
                    i as f32 / files.len() as f32,
                );
                fs::copy(file.path(), dir.join(name))?;
            }
        }
    } else {
        let path = work.path().join("torch.whl");
        let curl = PathBuf::from(std::env::var_os("SystemRoot").context("Missing SystemRoot")?)
            .join("System32/curl.exe");
        let mut child = Command::new(curl)
            .creation_flags(0x08000000)
            .args([
                "-q",
                "--fail",
                "--silent",
                "--proto",
                "=https",
                "--location",
                "--retry",
                "2",
                "--connect-timeout",
                "30",
                "--speed-time",
                "60",
                "--speed-limit",
                "1024",
                "--output",
            ])
            .arg(&path)
            .arg(URL)
            .spawn()
            .context("Cannot start curl.exe")?;
        loop {
            let mb = fs::metadata(&path).map_or(0, |m| m.len() / 1_000_000);
            report(
                format!("Downloading LibTorch: {mb} / 1991 MB"),
                mb as f32 / 3982.,
            );
            if let Some(status) = child.try_wait()? {
                ensure!(status.success(), "Download failed ({status})");
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(300));
        }
        extract(&path, &dir, &report)?;
    }
    for dll in ["torch_cuda.dll", "torch_cpu.dll", "c10.dll", "c10_cuda.dll"] {
        ensure!(dir.join(dll).is_file(), "Missing {dll}");
    }
    report("Loading LibTorch...".into(), 0.98);
    let target = app.join(kandinsky::RUNTIME);
    let old = work.path().join("old");
    if target.exists() {
        ensure!(
            target.join(kandinsky::BACKEND).is_file(),
            "Unrecognized kandinsky-runtime folder"
        );
        fs::rename(&target, &old)?;
    }
    if let Err(e) = fs::rename(&dir, &target)
        .map_err(anyhow::Error::from)
        .and_then(|_| kandinsky::activate(&target))
    {
        let backup = work.keep();
        if !dir.exists() {
            fs::rename(&target, &dir)?
        }
        if old.exists() {
            fs::rename(&old, &target)?
        }
        let _ = fs::remove_dir_all(backup);
        return Err(e);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_runtime_files() {
        assert!(runtime_dll("torch_cuda.dll"));
        assert!(runtime_dll("nvrtc64_130_0.alt.dll"));
        for name in [
            "../bad.dll",
            "torch_python.dll",
            "shm.dll",
            "other.exe",
            kandinsky::BACKEND,
        ] {
            assert!(!runtime_dll(name));
        }
    }

    #[test]
    fn corrupt_download_is_rejected() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("bad.whl");
        fs::write(&path, b"broken")?;
        assert!(extract(&path, dir.path(), &|_, _| {})
            .unwrap_err()
            .to_string()
            .contains("checksum"));
        Ok(())
    }

    #[cfg(feature = "kandinsky")]
    #[test]
    fn failed_activation_restores_runtime() -> Result<()> {
        let app = tempfile::tempdir()?;
        let old = app.path().join(kandinsky::RUNTIME);
        fs::create_dir(&old)?;
        fs::write(old.join(kandinsky::BACKEND), b"previous")?;
        let src = tempfile::tempdir()?;
        for name in ["torch_cuda.dll", "torch_cpu.dll", "c10.dll", "c10_cuda.dll"] {
            fs::write(src.path().join(name), b"invalid")?;
        }
        assert!(install(app.path(), Some(src.path()), |_, _| {}).is_err());
        assert_eq!(fs::read(old.join(kandinsky::BACKEND))?, b"previous");
        Ok(())
    }

    #[cfg(feature = "kandinsky")]
    #[test]
    #[ignore = "requires an empty test directory and either a download or a local CUDA runtime"]
    fn install_smoke() -> Result<()> {
        let app = PathBuf::from(std::env::var_os("TEST_INSTALL_DIR").unwrap());
        ensure!(!app.join(kandinsky::RUNTIME).exists());
        let source = std::env::var_os("TEST_TORCH_DIR").map(PathBuf::from);
        install(&app, source.as_deref(), |s, _| println!("{s}"))?;
        assert!(kandinsky::loaded());
        Ok(())
    }
}
