mod ffi;
mod tensor;
mod lm;

use lm::{Model, TrainConfig, Trainer};
use std::{env, fs::{self, File}, io::Write, time::{Duration, Instant}};

struct Log {
    file: File,
}

impl Log {
    fn new(path: &str) -> Result<Self, String> {
        Ok(Log { file: File::create(path).map_err(|e| e.to_string())? })
    }

    fn say(&mut self, msg: &str) -> Result<(), String> {
        println!("{msg}");
        writeln!(self.file, "{msg}").map_err(|e| e.to_string())?;
        self.file.flush().map_err(|e| e.to_string())
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("generate");

    let result = match mode {
        "train" => {
            let data = args.get(2).map(|s| s.as_str()).unwrap_or("input.txt");
            let steps = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(2000);
            let size = args.get(4).map(|s| s.as_str()).unwrap_or("medium");
            train(data, steps, size)
        }
        "generate" => {
            let path = args.get(2).map(|s| s.as_str()).unwrap_or("runs/medium/model.bin");
            let prompt = args.get(3).map(|s| s.as_str()).unwrap_or("ROMEO:");
            generate(path, prompt)
        }
        _ => Err(format!("unknown mode '{mode}', use 'train' or 'generate'")),
    };

    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn config_for(size: &str) -> Result<TrainConfig, String> {
    match size {
        "small" => Ok(TrainConfig { d_model: 32, heads: 2, d_ff: 128, layers: 2, max_t: 32, lr: 2e-3 }),
        "medium" => Ok(TrainConfig { d_model: 64, heads: 4, d_ff: 256, layers: 3, max_t: 32, lr: 2e-3 }),
        "large" => Ok(TrainConfig { d_model: 128, heads: 4, d_ff: 512, layers: 3, max_t: 32, lr: 2e-3 }),
        _ => Err(format!("unknown size '{size}', use small, medium or large")),
    }
}

fn generate(path: &str, prompt: &str) -> Result<(), String> {
    let mut log = Log::new(&format!("{}_samples.txt", path.trim_end_matches(".bin")))?;
    let mut model = Model::load(path)?;
    for temp in [0.2f32, 0.8, 1.0] {
        log.say(&format!("--- temp {temp} ---\n{}\n", model.generate(prompt, 300, temp, 42)?))?;
    }
    Ok(())
}

fn sample(trainer: &mut Trainer, path: &str, step: usize, log: &mut Log) -> Result<(), String> {
    trainer.save(path)?;
    let mut m = Model::load(path)?;
    log.say(&format!("--- step {step} ---\n{}\n", m.generate("ROMEO:", 200, 0.8, 42)?))
}

fn lr_at(step: usize, steps: usize, peak: f32, min_lr: f32, warmup: usize) -> f32 {
    if step < warmup {
        return peak * (step + 1) as f32 / warmup as f32;
    }
    let span = (steps.saturating_sub(warmup)).max(1) as f32;
    let p = (step - warmup) as f32 / span;
    min_lr + 0.5 * (peak - min_lr) * (1.0 + (std::f32::consts::PI * p).cos())
}

fn train(data: &str, steps: usize, size: &str) -> Result<(), String> {
    let cfg = config_for(size)?;
    let (b, seq) = (16, cfg.max_t);

    let dir = format!("runs/{size}");
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let model_path = format!("{dir}/model.bin");

    let mut log = Log::new(&format!("{dir}/log.txt"))?;
    let mut csv = File::create(format!("{dir}/loss.csv")).map_err(|e| e.to_string())?;
    writeln!(csv, "step,train_loss,val_loss").map_err(|e| e.to_string())?;

    let mut trainer = Trainer::new(data, &cfg)?;
    log.say(&format!("data: {data}  size: {size}  steps: {steps}  params: {}", trainer.num_params()))?;

    let mut train_time = Duration::ZERO;
    for i in 0..steps {
        if i % 1000 == 0 {
            sample(&mut trainer, &model_path, i, &mut log)?;
        }

        trainer.set_lr(lr_at(i, steps, cfg.lr, cfg.lr * 0.1, 200))?;
        let t = Instant::now();
        let loss = trainer.step(b, seq)?;
        train_time += t.elapsed();

        if i % 200 == 0 {
            let val = trainer.val_loss(b, seq, 10)?;
            writeln!(csv, "{i},{loss},{val}").map_err(|e| e.to_string())?;
            log.say(&format!("step {i}  loss {loss:.4}\n   val loss {val:.4}"))?;
        } else {
            writeln!(csv, "{i},{loss},").map_err(|e| e.to_string())?;
            if i % 50 == 0 { log.say(&format!("step {i}  loss {loss:.4}"))?; }
        }
    }

    sample(&mut trainer, &model_path, steps, &mut log)?;
    log.say(&format!("final val loss (50 batches): {:.4}", trainer.val_loss(b, seq, 50)?))?;

    let secs = train_time.as_secs_f64();
    log.say(&format!("done: {secs:.1} s training, {:.3} s/step", secs / steps as f64))?;
    Ok(())
}