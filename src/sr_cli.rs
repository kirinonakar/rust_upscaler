mod kandinsky;
#[allow(dead_code)]
mod model_folder;
fn main() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args_os().collect();
    anyhow::ensure!(
        (4..=5).contains(&args.len()),
        "Usage: kandinsky INPUT OUTPUT.png 2|4 [MODEL_DIR]"
    );
    let factor = args[3].to_string_lossy().parse()?;
    let image = image::open(&args[1])?.into_rgb8();
    let start = std::time::Instant::now();
    let folder = match args
        .get(4)
        .cloned()
        .or_else(|| std::env::var_os("KANDINSKY_MODELS"))
    {
        Some(dir) => dir.into(),
        None => model_folder::configured(&model_folder::app_dir()?)?,
    };
    let mut model = kandinsky::Model::open(&folder)?;
    eprintln!("Load {:?}", start.elapsed());
    let mut last = std::time::Instant::now();
    let output = model.upscale(&image, factor, || Ok(()), |i, n| {
        eprintln!("Tile {i}/{n} {:?}", last.elapsed());
        last = std::time::Instant::now();
    })?;
    output.save(&args[2])?;
    Ok(())
}
