//! Command line entry point: run the web UI, process one video, or ask a question.

use std::collections::HashMap;
use std::io::{BufWriter, Write as _};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context as _, bail};
use clap::{Args, Parser, Subcommand};
use vit_ask::{answer_question, gather_context};
use vit_find::{DecisionClient, find_moments};
use vit_llm::{ChatClient, ChatOptions};
use vit_pipeline::{
    DescribeMode, MakeModel, MakeOptions, PipelineConfig, new_video_id, plan_video, process_video,
    store_processed, video_dir,
};
use vit_score::{Score, load_facts, load_timeline, score};
use vit_server::AppState;
use vit_store::{Status, Store, UsageEntry, UsageKind};

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(flatten)]
    common: Common,
    #[command(subcommand)]
    command: Command,
}

#[derive(Args)]
struct Common {
    /// Folder for the database, uploaded videos and sampled frames.
    #[arg(long, global = true, default_value = "data")]
    data_dir: PathBuf,
    /// ONNX detector model.
    #[arg(long, global = true, default_value = "models/yolo26s.onnx")]
    detector: PathBuf,
    /// Frames sampled from each second of video for the detector and the motion check.
    #[arg(long, global = true, default_value_t = 5, value_parser = clap::value_parser!(u32).range(1..=30))]
    frames_per_second: u32,
    /// Model that describes events.
    #[arg(long, global = true, default_value = "anthropic/claude-haiku-5.5")]
    describe_model: String,
    /// What the describing model is shown: frames with details of every person and vehicle,
    /// plain frames of each event, a clip of each event, or clips of the whole video with no
    /// detector step.
    #[arg(long, global = true, default_value = "details", value_parser = parse_mode)]
    describe_mode: DescribeMode,
    /// Most close-ups of people and vehicles shown with one event in the details mode; 0 sends none.
    #[arg(long, global = true, default_value_t = 6)]
    close_ups: usize,
    /// Detections saved by another detector (JSON keyed by frame file name), replayed in place
    /// of the detector model. For comparing detectors.
    #[arg(long, global = true)]
    detections: Option<PathBuf>,
    /// Suggestions from a classifier (JSON object: close-up file name to text, e.g.
    /// `{"e_0003_1.jpg": "the make is probably Audi"}`), passed to the describing model with
    /// that close-up. For testing classifiers.
    #[arg(long, global = true)]
    hints: Option<PathBuf>,
    /// Local model that suggests a make for the vehicles in close-ups (ONNX, see README);
    /// without it no make is suggested.
    #[arg(long, global = true)]
    make_classifier: Option<PathBuf>,
    /// Labels file of the make classifier, written by the export script.
    #[arg(long, global = true, default_value = "models/siglip2-makes.json")]
    make_labels: PathBuf,
    /// Model that describes events from video clips (the two clip modes); it must accept video.
    #[arg(long, global = true, default_value = "meta/muse-ember")]
    video_model: String,
    /// Frames per second kept in clips sent to the video model.
    #[arg(long, global = true, default_value_t = 5)]
    clip_fps: u32,
    /// Clips wider than this many pixels are downscaled.
    #[arg(long, global = true, default_value_t = 1920)]
    clip_width: u32,
    /// Model that answers questions.
    #[arg(long, global = true, default_value = "anthropic/claude-haiku-5.5")]
    ask_model: String,
    /// Name of the variable holding the API key, read from the environment or the env file.
    #[arg(long, global = true, default_value = "OPENROUTER_API_KEY")]
    api_key_name: String,
    /// File with KEY=VALUE lines to read the API key from when it is not in the environment.
    #[arg(long, global = true, default_value = ".env")]
    env_file: PathBuf,
}

/// A ground truth with its fact list and, if there is one, its list of detail facts.
struct Loaded {
    truth: Vec<vit_core::SecondRecord>,
    facts: Vec<vit_score::Fact>,
    details: Option<Vec<vit_score::Fact>>,
}

/// Where the ground truth and the fact lists are.
#[derive(Args)]
struct Reference {
    /// Test video number: uses `<fixtures>/<N>_ground_truth.jsonl`, `<fixtures>/<N>_facts.json` and,
    /// if it exists, `<fixtures>/<N>_details.json`.
    #[arg(long, conflicts_with_all = ["truth", "facts"], required_unless_present_all = ["truth", "facts"])]
    fixture: Option<String>,
    /// Folder holding the numbered ground truths and fact lists.
    #[arg(long, default_value = "tests/fixtures")]
    fixtures: PathBuf,
    /// Ground-truth timeline, one JSON record per line.
    #[arg(long, requires = "facts")]
    truth: Option<PathBuf>,
    /// Fact list, a JSON array.
    #[arg(long, requires = "truth")]
    facts: Option<PathBuf>,
    /// Detail facts (clothing, colours, makes, plates), a JSON array scored separately.
    #[arg(long, conflicts_with = "fixture")]
    details: Option<PathBuf>,
}

impl Reference {
    fn load(&self) -> anyhow::Result<Loaded> {
        let (truth, facts, details) = match (&self.fixture, &self.truth, &self.facts) {
            (Some(number), _, _) => (
                self.fixtures.join(format!("{number}_ground_truth.jsonl")),
                self.fixtures.join(format!("{number}_facts.json")),
                Some(self.fixtures.join(format!("{number}_details.json"))).filter(|path| path.is_file()),
            ),
            (None, Some(truth), Some(facts)) => (truth.clone(), facts.clone(), self.details.clone()),
            _ => bail!("give --fixture N, or both --truth and --facts"),
        };
        Ok(Loaded {
            truth: load_timeline(&truth).context("could not load the ground truth")?,
            facts: load_facts(&facts).context("could not load the fact list")?,
            details: details
                .map(|path| load_facts(&path).context("could not load the detail facts"))
                .transpose()?,
        })
    }
}

#[derive(Subcommand)]
enum Command {
    /// Start the web UI.
    Serve {
        #[arg(long, default_value = "127.0.0.1:8080")]
        address: SocketAddr,
    },
    /// Process one video file and store its timeline.
    Process {
        video: PathBuf,
        /// Also write the timeline as JSON lines to this file.
        #[arg(long)]
        export: Option<PathBuf>,
    },
    /// Ask a question about a processed video.
    Ask { video_id: String, question: String },
    /// Score exported timelines against a ground truth and fact list.
    Score {
        #[command(flatten)]
        reference: Reference,
        /// Timelines written by `process --export`.
        #[arg(required = true)]
        timelines: Vec<PathBuf>,
    },
    /// Process a video several times without storing it, and report facts found, time and cost per run.
    Bench {
        video: PathBuf,
        #[command(flatten)]
        reference: Reference,
        /// How many times to process the video.
        #[arg(long, default_value_t = 3)]
        runs: u32,
    },
    /// Sample a video and run the gate only, then print as JSON which seconds would be
    /// described and which close-ups would be cut. Makes no model calls.
    Plan {
        video: PathBuf,
        /// Folder for the sampled frames and close-ups; it is kept.
        #[arg(long)]
        out: PathBuf,
    },
    /// List the events that answer a question, using a fast decision model instead of a written answer.
    Find {
        video_id: String,
        question: String,
        /// Decision model to use: clef-omni or sage-2. Defaults to the first one with a key.
        #[arg(long)]
        finder: Option<String>,
    },
}

/// Reads `KEY=VALUE` lines; blank lines and `#` comments are skipped, quotes around values removed.
fn parse_env_file(text: &str) -> HashMap<String, String> {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .filter_map(|line| line.split_once('='))
        .map(|(key, value)| {
            let value = value.trim();
            let unquoted = value
                .strip_prefix('"')
                .and_then(|rest| rest.strip_suffix('"'))
                .or_else(|| value.strip_prefix('\'').and_then(|rest| rest.strip_suffix('\'')))
                .unwrap_or(value);
            (key.trim().to_owned(), unquoted.to_owned())
        })
        .collect()
}

/// Reads a non-empty value from the environment, or else from the env file.
fn secret(common: &Common, name: &str) -> Option<String> {
    if let Ok(value) = std::env::var(name)
        && !value.is_empty()
    {
        return Some(value);
    }
    std::fs::read_to_string(&common.env_file)
        .ok()
        .and_then(|text| parse_env_file(&text).remove(name))
        .filter(|value| !value.is_empty())
}

/// The decision models a key is configured for: Cloudflare Clef-omni first, then Levanto Sage2.
fn finders(common: &Common) -> anyhow::Result<Vec<DecisionClient>> {
    let mut found = Vec::new();
    if let (Some(account), Some(token)) =
        (secret(common, "CLOUDFLARE_ACCOUNT_ID"), secret(common, "CLOUDFLARE_AUTH_TOKEN"))
    {
        found.push(DecisionClient::clef_omni(&account, &token).context("could not set up Clef-omni")?);
    }
    if let Some(key) = secret(common, "SAGE_API_KEY") {
        found.push(DecisionClient::sage2(&key).context("could not set up Sage2")?);
    }
    Ok(found)
}

fn api_key(common: &Common) -> anyhow::Result<String> {
    secret(common, &common.api_key_name).with_context(|| {
        format!("{} is not set in the environment or in {}", common.api_key_name, common.env_file.display())
    })
}

fn client(model: &str, key: &str) -> anyhow::Result<Arc<ChatClient>> {
    let client = ChatClient::new(ChatOptions::new(model, key))
        .with_context(|| format!("could not set up the model client for {model}"))?;
    Ok(Arc::new(client))
}

fn open_store(common: &Common) -> anyhow::Result<Store> {
    std::fs::create_dir_all(&common.data_dir)
        .with_context(|| format!("could not create data folder {}", common.data_dir.display()))?;
    let path = common.data_dir.join("timeline.sqlite");
    Store::open(&path).with_context(|| format!("could not open the database at {}", path.display()))
}

fn parse_mode(text: &str) -> Result<DescribeMode, String> {
    DescribeMode::parse(text).ok_or_else(|| "expected frames, details, event-clips or whole-video".to_owned())
}

fn pipeline_config(common: &Common) -> anyhow::Result<Arc<PipelineConfig>> {
    if !common.detector.is_file() {
        bail!("detector model {} not found; export it first (see README)", common.detector.display());
    }
    let mut config = PipelineConfig::new(common.detector.clone());
    config.mode = common.describe_mode;
    config.prepare.per_second = common.frames_per_second;
    config.clip.fps = common.clip_fps;
    config.clip.max_width = common.clip_width;
    config.close_ups = common.close_ups;
    config.detections.clone_from(&common.detections);
    if let Some(path) = &common.hints {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading hints {}", path.display()))?;
        config.hints =
            serde_json::from_str(&text).with_context(|| format!("parsing hints {}", path.display()))?;
    }
    if let Some(model) = &common.make_classifier {
        if !model.is_file() || !common.make_labels.is_file() {
            bail!(
                "make classifier {} or its labels {} not found; export them first (see README)",
                model.display(),
                common.make_labels.display()
            );
        }
        config.makes = Some(MakeModel {
            model: model.clone(),
            labels: common.make_labels.clone(),
            options: MakeOptions::default(),
        });
    }
    Ok(Arc::new(config))
}

/// The describe mode as shown in bench results, with the close-up limit in the details mode.
fn mode_text(common: &Common) -> String {
    match common.describe_mode {
        DescribeMode::Details => format!("details, up to {} close-ups", common.close_ups),
        mode => mode.as_str().to_owned(),
    }
}

/// The model that describes events in the chosen mode: the video model for the clip modes.
fn describe_model(common: &Common) -> &str {
    if common.describe_mode.uses_clips() { &common.video_model } else { &common.describe_model }
}

async fn serve(common: &Common, address: SocketAddr) -> anyhow::Result<()> {
    let key = api_key(common)?;
    let state = AppState::new(
        open_store(common)?,
        common.data_dir.clone(),
        client(&common.describe_model, &key)?,
        client(&common.ask_model, &key)?,
        pipeline_config(common)?,
    )
    .with_finders(finders(common)?)
    .with_video_describer(client(&common.video_model, &key)?);
    println!("Open http://{address} in your browser");
    vit_server::serve(state, address).await.with_context(|| format!("the server on {address} stopped"))
}

async fn process(common: &Common, video: &Path, export: Option<&Path>) -> anyhow::Result<()> {
    let key = api_key(common)?;
    let store = open_store(common)?;
    let describe = client(describe_model(common), &key)?;
    let video = video.canonicalize().with_context(|| format!("video {} not found", video.display()))?;
    let name = video.file_name().and_then(|n| n.to_str()).unwrap_or("video").to_owned();
    let id = new_video_id(0);
    let work_dir = video_dir(&common.data_dir, &id);
    store.insert_video(&id, &name, &video.display().to_string()).context("could not register the video")?;
    let started = std::time::Instant::now();
    let progress = |stage: &str| println!("[{:6.1}s] {stage}", started.elapsed().as_secs_f64());
    let result = async {
        let config = pipeline_config(common)?;
        let processed = process_video(&video, &work_dir, describe.clone(), config, progress).await?;
        store_processed(&store, &id, &processed).context("could not save the timeline")?;
        Ok::<_, anyhow::Error>(processed)
    }
    .await;
    let processed = match result {
        Ok(processed) => processed,
        Err(error) => {
            store
                .set_status(&id, Status::Failed, "", Some(&error.to_string()))
                .context("could not record the failure")?;
            return Err(error).with_context(|| format!("processing {} failed", video.display()));
        }
    };
    let summary = processed.summary();
    store.set_status(&id, Status::Done, &summary, None).context("could not mark the video done")?;
    if let Some(path) = export {
        let file =
            std::fs::File::create(path).with_context(|| format!("could not create {}", path.display()))?;
        let mut file = BufWriter::new(file);
        for row in &processed.rows {
            let line = serde_json::to_string(&row.record).context("could not serialise a timeline record")?;
            writeln!(file, "{line}").with_context(|| format!("could not write {}", path.display()))?;
        }
        file.flush().with_context(|| format!("could not write {}", path.display()))?;
    }
    let usage = describe.usage();
    println!("video id: {id}");
    println!("{summary} in {:.1}s", started.elapsed().as_secs_f64());
    println!(
        "model calls: {}, input tokens: {}, output tokens: {}, cost: ${:.4}",
        usage.calls,
        usage.input_tokens,
        usage.output_tokens,
        micros_to_dollars(usage.cost_micros)
    );
    for step in &processed.steps {
        println!("  {:<20} {:>7.1}s  {}", step.step, step.seconds, step.tool);
    }
    for event in &processed.events {
        println!("  [{:.1}-{:.1}s] {}", event.t_start, event.t_end, event.summary);
        if !event.left_behind.is_empty() {
            println!("      left behind: {}", event.left_behind.join("; "));
        }
    }
    Ok(())
}

/// Millionths of a dollar as dollars, for display only.
fn micros_to_dollars(micros: u64) -> f64 {
    #[expect(clippy::cast_precision_loss)]
    let dollars = micros as f64 / 1_000_000.0;
    dollars
}

async fn ask(common: &Common, video_id: &str, question: &str) -> anyhow::Result<()> {
    let key = api_key(common)?;
    let store = open_store(common)?;
    let context =
        gather_context(&store, video_id, question).context("could not read the video's timeline")?;
    let ask_client = client(&common.ask_model, &key)?;
    let started = std::time::Instant::now();
    let answer = answer_question(&ask_client, &context, question)
        .await
        .context("the model could not answer the question")?;
    let (seconds, usage) = (started.elapsed().as_secs_f64(), ask_client.usage());
    println!("{}", answer.answer);
    for citation in &answer.citations {
        println!("  [{:.1}-{:.1}s] {}", citation.t_start, citation.t_end, citation.note);
    }
    println!(
        "model: {}, time: {seconds:.1}s, input tokens: {}, output tokens: {}, cost: ${:.6}",
        common.ask_model,
        usage.input_tokens,
        usage.output_tokens,
        micros_to_dollars(usage.cost_micros)
    );
    let entry = UsageEntry {
        kind: UsageKind::Question,
        step: question.trim().chars().take(200).collect(),
        tool: common.ask_model.clone(),
        seconds,
        calls: usage.calls,
        input_tokens: usage.input_tokens,
        output_tokens: usage.output_tokens,
        cost_micros: usage.cost_micros,
    };
    store.record_usage(video_id, &[entry]).context("could not record the question's usage")
}

/// One line: facts found, field accuracy, what the gate did, and the facts not fully found.
fn score_line(result: &Score) -> String {
    let fields: Vec<String> = result
        .field_accuracy
        .iter()
        .map(|(name, accuracy)| format!("{name} {:.0}%", accuracy * 100.0))
        .collect();
    let gate = match result.active {
        Some((active, missed)) => format!("{missed} of {active} active seconds missed"),
        None => "ground truth has no idle seconds".to_owned(),
    };
    let weak: Vec<String> =
        result.weak_facts().iter().map(|(name, recall)| format!("{name} {recall:.2}")).collect();
    format!(
        "facts {:.1}% | {} | described {} of {} seconds, {gate} | not fully found: {}",
        result.facts_found() * 100.0,
        fields.join(", "),
        result.described,
        result.seconds,
        if weak.is_empty() { "nothing".to_owned() } else { weak.join("; ") }
    )
}

/// One line: detail facts found and the ones that were not.
fn details_line(result: &Score) -> String {
    let weak: Vec<&str> = result.weak_facts().iter().map(|(name, _)| *name).collect();
    format!(
        "details {:.1}% ({} of {}) | not found: {}",
        result.facts_found() * 100.0,
        result.fact_recall.len() - weak.len(),
        result.fact_recall.len(),
        if weak.is_empty() { "nothing".to_owned() } else { weak.join("; ") }
    )
}

fn score_timelines(reference: &Reference, timelines: &[PathBuf]) -> anyhow::Result<()> {
    let loaded = reference.load()?;
    for path in timelines {
        let predicted = load_timeline(path).with_context(|| format!("could not load {}", path.display()))?;
        let result =
            score(&loaded.truth, &predicted, &loaded.facts).context("could not score the timeline")?;
        println!("{}: {}", path.display(), score_line(&result));
        if let Some(details) = &loaded.details {
            let result =
                score(&loaded.truth, &predicted, details).context("could not score the detail facts")?;
            println!("    {}", details_line(&result));
        }
    }
    Ok(())
}

/// Average, lowest and highest of a list of percentages, as text.
fn spread(values: &[f64]) -> String {
    #[expect(clippy::cast_precision_loss)]
    let count = values.len().max(1) as f64;
    let (low, high) =
        values.iter().fold((f64::MAX, f64::MIN), |(low, high), value| (low.min(*value), high.max(*value)));
    format!("average {:.1}% (lowest {low:.1}%, highest {high:.1}%)", values.iter().sum::<f64>() / count)
}

async fn bench(common: &Common, video: &Path, reference: &Reference, runs: u32) -> anyhow::Result<()> {
    let Loaded { truth, facts, details } = reference.load()?;
    let key = api_key(common)?;
    let video = video.canonicalize().with_context(|| format!("video {} not found", video.display()))?;
    let work_dir = common.data_dir.join("bench");
    let runs = runs.max(1);
    let (mut found, mut details_found, mut seconds, mut dollars) = (Vec::new(), Vec::new(), 0.0, 0.0);
    let mut tokens = (0, 0);
    for run in 1..=runs {
        // A fresh client per run, so its usage is this run's alone.
        let describe = client(describe_model(common), &key)?;
        let started = std::time::Instant::now();
        let processed = process_video(&video, &work_dir, describe.clone(), pipeline_config(common)?, |_| {})
            .await
            .with_context(|| format!("run {run} failed"))?;
        let elapsed = started.elapsed().as_secs_f64();
        let records: Vec<_> = processed.rows.iter().map(|row| row.record.clone()).collect();
        let result = score(&truth, &records, &facts).context("could not score the run")?;
        let usage = describe.usage();
        let steps: Vec<String> = processed
            .steps
            .iter()
            .filter(|step| step.seconds >= 0.05)
            .map(|step| format!("{} {:.1}s", step.step.to_lowercase(), step.seconds))
            .collect();
        println!(
            "run {run}: {} | {} events, {} calls, {elapsed:.1}s ({}), ${:.4}",
            score_line(&result),
            processed.events.len(),
            usage.calls,
            steps.join(", "),
            micros_to_dollars(usage.cost_micros)
        );
        println!("    input tokens {}, output tokens {}", usage.input_tokens, usage.output_tokens);
        if let Some(details) = &details {
            let result = score(&truth, &records, details).context("could not score the detail facts")?;
            println!("    {}", details_line(&result));
            details_found.push(result.facts_found() * 100.0);
        }
        tokens = (tokens.0 + usage.input_tokens, tokens.1 + usage.output_tokens);
        found.push(result.facts_found() * 100.0);
        seconds += elapsed;
        dollars += micros_to_dollars(usage.cost_micros);
    }
    let count = f64::from(runs);
    let details_text = if details_found.is_empty() {
        String::new()
    } else {
        format!(", details {}", spread(&details_found))
    };
    println!(
        "{} runs of {} with {} ({}): facts {}{details_text}, {:.1}s and ${:.4} per run, {} input and {} output tokens per run",
        runs,
        video.file_name().and_then(|name| name.to_str()).unwrap_or("video"),
        describe_model(common),
        mode_text(common),
        spread(&found),
        seconds / count,
        dollars / count,
        tokens.0 / u64::from(runs),
        tokens.1 / u64::from(runs)
    );
    // The sampled frames are only needed while a run is in progress.
    std::fs::remove_dir_all(&work_dir).with_context(|| format!("could not remove {}", work_dir.display()))
}

async fn plan(common: &Common, video: &Path, out: &Path) -> anyhow::Result<()> {
    let video = video.canonicalize().with_context(|| format!("video {} not found", video.display()))?;
    let planned = plan_video(&video, out, pipeline_config(common)?)
        .await
        .with_context(|| format!("planning {} failed", video.display()))?;
    let events: Vec<_> = planned
        .events
        .iter()
        .zip(&planned.close_ups)
        .map(|(seconds, close_ups)| {
            let close_ups: Vec<_> = close_ups
                .iter()
                .map(|shown| {
                    serde_json::json!({
                        "label": shown.label, "second": shown.second, "path": shown.path, "hint": shown.hint,
                    })
                })
                .collect();
            serde_json::json!({"seconds": seconds, "close_ups": close_ups})
        })
        .collect();
    let report =
        serde_json::json!({"frames": out.join("frames"), "seconds": planned.seconds, "events": events});
    println!("{report}");
    Ok(())
}

async fn find(common: &Common, video_id: &str, question: &str, finder: Option<&str>) -> anyhow::Result<()> {
    let store = open_store(common)?;
    let available = finders(common)?;
    let client = match finder {
        Some(name) => available.iter().find(|client| client.name() == name),
        None => available.first(),
    }
    .context(
        "no matching decision model: set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_AUTH_TOKEN (clef-omni) \
         or SAGE_API_KEY (sage-2)",
    )?;
    store.video(video_id).context("could not read the video")?;
    let events = store.events(video_id).context("could not read the video's events")?;
    let found = find_moments(client, &events, question).await.context("the search failed")?;
    if let Some(yes) = found.answer_yes {
        println!("answer: {} ({:.0}% yes)", if yes > 0.5 { "yes" } else { "no" }, yes * 100.0);
    }
    for moment in &found.moments {
        println!(
            "  event {} [{:.1}-{:.1}s] {:.0}%",
            moment.index,
            moment.t_start,
            moment.t_end,
            moment.confidence * 100.0
        );
    }
    println!(
        "model: {}, time: {:.1}s, input tokens: {}, cost: ${:.6}",
        found.model,
        found.seconds,
        found.input_tokens,
        micros_to_dollars(found.cost_micros)
    );
    Ok(())
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info,ort=warn".into()),
        )
        .init();
    let cli = Cli::parse();
    match &cli.command {
        Command::Serve { address } => serve(&cli.common, *address).await,
        Command::Process { video, export } => process(&cli.common, video, export.as_deref()).await,
        Command::Ask { video_id, question } => ask(&cli.common, video_id, question).await,
        Command::Score { reference, timelines } => score_timelines(reference, timelines),
        Command::Bench { video, reference, runs } => bench(&cli.common, video, reference, *runs).await,
        Command::Plan { video, out } => plan(&cli.common, video, out).await,
        Command::Find { video_id, question, finder } => {
            find(&cli.common, video_id, question, finder.as_deref()).await
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_file_lines_are_parsed_with_comments_and_quotes() {
        let parsed = parse_env_file("# note\nA=1\n\nB = \"two words\"\nC='x'\nbroken line\nD=\n");
        assert_eq!(parsed.get("A").map(String::as_str), Some("1"));
        assert_eq!(parsed.get("B").map(String::as_str), Some("two words"));
        assert_eq!(parsed.get("C").map(String::as_str), Some("x"));
        assert_eq!(parsed.get("D").map(String::as_str), Some(""));
        assert_eq!(parsed.len(), 4);
    }

    #[test]
    fn command_line_parses_each_subcommand() {
        let cli = Cli::try_parse_from(["vi-tracker", "process", "clip.mp4", "--export", "t.jsonl"]);
        assert!(matches!(cli.map(|c| c.command), Ok(Command::Process { .. })));
        let cli =
            Cli::try_parse_from(["vi-tracker", "serve", "--address", "127.0.0.1:9000", "--data-dir", "d"]);
        assert!(cli.is_ok());
        assert!(Cli::try_parse_from(["vi-tracker", "ask", "only-id"]).is_err());
        let cli =
            Cli::try_parse_from(["vi-tracker", "plan", "clip.mp4", "--out", "d", "--detections", "b.json"]);
        assert!(matches!(cli.map(|c| c.command), Ok(Command::Plan { .. })));
        assert!(Cli::try_parse_from(["vi-tracker", "plan", "clip.mp4"]).is_err());
    }
}
