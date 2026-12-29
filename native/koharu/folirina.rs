// Thin Folirina host for the pinned upstream Koharu pipeline.
// Session/import pattern adapted from Koharu's pipeline/examples/run.rs,
// Copyright 2025-2026 Mayo Takanashi and Koharu contributors (MIT OR Apache-2.0).
use std::{path::PathBuf, sync::Arc};
use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use image::GrayImage;
use koharu_pipeline::{Area, Event, Inpainter, Outcome, Pipeline, PipelineConfig, Request, Stage, Target};
use koharu_renderer::Renderer;
use koharu_scene::{Edit, Hash, Meta, Op, Rect, Session};
use parking_lot::Mutex;

#[derive(Parser)]
#[command(version = "1.0.0", about = "Folirina Koharu native cleanup, protocol 1")]
struct Args {
    #[arg(long)] input: PathBuf,
    #[arg(long)] output: PathBuf,
    #[arg(long)] changed: PathBuf,
    #[arg(long)] project: PathBuf,
    #[arg(long)] mask: Option<PathBuf>,
    #[arg(long)] include_sfx: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    ensure!([&args.output, &args.changed, &args.project].iter().all(|p| !p.exists()),
            "Output paths must be new");
    ensure!(args.output != args.changed && args.output != args.project && args.changed != args.project,
            "Output paths must be distinct");
    let bytes = fs_err::read(&args.input)?;
    let background = Some(Hash::of(&bytes));
    let mut session = Session::create(&args.project, Meta::default())?;
    session.apply(Edit {
        label: "Folirina source".to_owned(),
        ops: vec![Op::AddFile { bytes }, Op::AddPage {
            id: None, index: 0, size: None, background, region: None, name: None,
        }],
    })?;
    let page = session.project().pages().next().context("Missing input page")?.id;
    let renderer = Renderer::get();
    let before = renderer.render(&session, page)?.unlettered().rasterize()?.image;
    let (w,h) = before.dimensions();
    let mut allowed = None;
    let (target, stages) = if let Some(file) = &args.mask {
        let mask = image::open(file)?.to_luma8();
        ensure!(mask.dimensions() == (w,h), "Brush mask dimensions differ from the page");
        let (mut x0,mut y0,mut x1,mut y1) = (w,h,0,0);
        for (x,y,pixel) in mask.enumerate_pixels() {
            if pixel[0] > 0 { x0=x0.min(x); y0=y0.min(y); x1=x1.max(x+1); y1=y1.max(y+1); }
        }
        ensure!(x0<x1 && y0<y1, "Brush mask is empty");
        let pixels=image::imageops::crop_imm(&mask,x0,y0,x1-x0,y1-y0).to_image().into_raw();
        let rect=Rect{x:x0 as i32,y:y0 as i32,width:x1-x0,height:y1-y0};
        allowed=Some(mask);
        (Target::Area{page, area:Area{rect,pixels},prompt:None,layer:None},
         [Stage::Inpaint].into_iter().collect())
    } else {
        (Target::Pages(vec![page]), [Stage::Detect,Stage::Inpaint].into_iter().collect())
    };
    let session=Arc::new(Mutex::new(session));
    let mut config=koharu_config::get::<PipelineConfig>()?;
    config.detector.onomatopoeia=args.include_sfx;
    config.inpainter.model=Inpainter::Lama;
    let pipeline=Pipeline::new(config);
    let mut events=pipeline.events();
    let run=pipeline.run(Arc::clone(&session), Request{target,stages,config:None})?;
    let mut inpainted = false;
    loop {
        match events.recv().await? {
            Event::Failed{run:id,reason,..} if id==run => bail!("Koharu stage failed: {reason}"),
            Event::Finished{run:id,stage:Stage::Inpaint,..} if id==run => inpainted=true,
            Event::Ended{run:id,outcome} if id==run => {
                ensure!(matches!(outcome,Outcome::Done) && inpainted,"Native cleanup did not finish");
                break;
            }
            _=>{}
        }
    }
    let after=renderer.render(&session.lock(),page)?.unlettered().rasterize()?.image;
    ensure!(after.dimensions()==(w,h),"Native renderer changed page dimensions");
    let mut changed=GrayImage::new(w,h);
    for (x,y,pixel) in after.enumerate_pixels() {
        if pixel!=before.get_pixel(x,y) {
            ensure!(allowed.as_ref().is_none_or(|mask|mask.get_pixel(x,y)[0]>0),
                    "Native brush changed pixels outside the gesture");
            changed.get_pixel_mut(x,y)[0]=255;
        }
    }
    after.save(&args.output)?;
    changed.save(&args.changed)?;
    Ok(())
}
