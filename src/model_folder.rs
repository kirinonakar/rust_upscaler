use anyhow::{ensure, Context, Result};
use std::{
    fs,
    io::ErrorKind,
    path::{Path, PathBuf},
};

pub fn app_dir() -> Result<PathBuf> {
    let mut path = std::env::current_exe()?;
    ensure!(path.pop(), "Missing executable directory");
    Ok(path)
}

const SETTINGS: &str = "model-folder.json";

pub fn configured(app: &Path) -> Result<PathBuf> {
    let path = app.join(SETTINGS);
    match fs::read(&path) {
        Ok(data) => {
            let folder: PathBuf =
                serde_json::from_slice(&data).context("Invalid model-folder.json")?;
            ensure!(folder.is_absolute(), "Model path must be absolute");
            Ok(folder)
        }
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(app.join("models")),
        Err(e) => Err(e.into()),
    }
}

pub fn save(app: &Path, folder: &Path) -> Result<()> {
    let path = app.join(SETTINGS);
    if folder == app.join("models") {
        match fs::remove_file(path) {
            Err(e) if e.kind() != ErrorKind::NotFound => return Err(e.into()),
            _ => {}
        }
    } else {
        ensure!(folder.is_absolute(), "Model path must be absolute");
        fs::write(path, serde_json::to_vec(folder)?)?;
    }
    Ok(())
}

pub fn scan(folder: &Path) -> Result<Vec<String>> {
    let mut names = Vec::new();
    for entry in fs::read_dir(folder)? {
        let path = entry?.path();
        if path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("onnx"))
            && path.is_file()
        {
            names.push(path.file_name().unwrap().to_string_lossy().into_owned());
        }
    }
    #[cfg(feature = "kandinsky")]
    if crate::kandinsky::files(folder).is_some() {
        names.push(crate::kandinsky::NAME.to_owned());
    }
    names.sort();
    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folder_selection_and_reset() -> Result<()> {
        let app = std::env::temp_dir().join(format!("upscaler-path-{}", std::process::id()));
        fs::create_dir(&app)?;
        let default = app.join("models");
        assert_eq!(configured(&app)?, default);
        fs::create_dir(&default)?;
        fs::write(app.join("outside.onnx"), [])?;
        fs::write(default.join("test.ONNX"), [])?;
        assert_eq!(scan(&default)?, ["test.ONNX"]);
        let custom = app.join("폴더 [2]");
        fs::create_dir(&custom)?;
        fs::write(custom.join("selected.onnx"), [])?;
        save(&app, &custom)?;
        assert_eq!(scan(&configured(&app)?)?, ["selected.onnx"]);
        #[cfg(feature = "kandinsky")]
        {
            fs::write(custom.join(crate::kandinsky::NAME), [])?;
            fs::write(custom.join("ae.safetensors"), [])?;
            assert_eq!(scan(&custom)?, [crate::kandinsky::NAME, "selected.onnx"]);
        }
        save(&app, &default)?;
        assert_eq!(configured(&app)?, default);
        fs::remove_dir_all(app)?;
        Ok(())
    }
}
