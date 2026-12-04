mod audio;
mod config;
mod credentials;
mod dav_server;
mod folders;
mod pipeline;
mod state;

use std::{path::PathBuf, process::ExitCode, thread};

use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use config::Config;
use folders::Folders;
use state::State;

#[derive(Parser)]
#[command(
    version,
    about = "Accept Notability backups, render PDFs, and transcribe recordings locally"
)]
struct Cli {
    /// Path to the TOML configuration.
    #[arg(long, global = true, default_value_os_t = config::default_path())]
    config: PathBuf,
    #[command(subcommand)]
    command: Action,
}

#[derive(Subcommand)]
enum Action {
    /// Create notability and processed, generate the backup account and store its password in Keychain.
    Setup {
        root: PathBuf,
        #[arg(long, default_value_t = config::listen())]
        listen: std::net::SocketAddr,
        #[arg(long, default_value_t = config::backup_user())]
        username: String,
    },
    /// Show the local WebDAV connection details or copy its password.
    Credentials {
        #[arg(long)]
        copy: bool,
        /// Create the account in Keychain if it has no valid password.
        #[arg(long)]
        initialize: bool,
    },
    /// Generate a LaunchAgent plist for this binary and config.
    LaunchAgent {
        output: PathBuf,
        /// Stable path of the installed executable, such as a versioned installation symlink.
        #[arg(long)]
        executable: Option<PathBuf>,
    },
    /// Check the local model, tools, source and writable destination.
    Doctor,
    /// Run the WebDAV server and processor, or process one settled scan.
    Run {
        #[arg(long)]
        once: bool,
        /// Watch the managed notability folder without running the backup endpoint.
        #[arg(long, conflicts_with = "once")]
        local: bool,
    },
    /// List local processing counts and failures.
    Status,
    /// Clear retry delays for failed notes or rebuild a specific note.
    Retry {
        /// Original file path relative to the configured source folder.
        path: Option<String>,
    },
    /// Render a native note locally and report embedded recording count.
    Render { input: PathBuf, output: PathBuf },
}

fn run(cli: Cli) -> Result<()> {
    if let Action::Render { input, output } = &cli.command {
        let count = pipeline::render(input, output)?;
        println!("Rendered PDF. Embedded recordings: {count}.");
        return Ok(());
    }
    if let Action::Setup {
        root,
        listen,
        username,
    } = cli.command
    {
        return credentials::setup(&cli.config, root, listen, username);
    }
    let config = Config::read(&cli.config)?;
    if let Action::Credentials { copy, initialize } = cli.command {
        if initialize {
            credentials::initialize(&config)?;
        }
        return credentials::show(&config, copy);
    }
    if let Action::LaunchAgent { output, executable } = &cli.command {
        return write_launch_agent(&cli.config, &config, output, executable.as_deref());
    }
    if matches!(cli.command, Action::Doctor) {
        audio::doctor(&config)?;
        let folders = Folders::open(
            &config.source_dir(),
            &config.processed_dir(),
            &config.state_dir,
        )?;
        state::private_directory(&config.state_dir)?;
        folders.check_writable()?;
        credentials::load(&config)?;
        println!("Local tools, model, private state, source and processed folders are available.");
        return Ok(());
    }
    let state = State::open(&config.state_dir, &config.identity())?;

    match cli.command {
        Action::Status => state.print_status(),
        Action::Retry { path } => {
            let count = state.retry(path.as_deref())?;
            println!("Queued {count} note(s) for another attempt.");
            Ok(())
        }
        Action::Run { once, local } => {
            let _lock = State::lock(&config.state_dir)?;
            let folders = Folders::open(
                &config.source_dir(),
                &config.processed_dir(),
                &config.state_dir,
            )?;
            if once {
                let mut worker = pipeline::Worker::new(&config, folders, state);
                let first = worker.scan()?.errors;
                thread::sleep(config.settle());
                let second = worker.scan()?.errors;
                ensure!(
                    first + second == 0,
                    "{} note job(s) failed. See status for details.",
                    first + second
                );
                return Ok(());
            }
            if local {
                let (wake, signals) = std::sync::mpsc::sync_channel(1);
                return pipeline::Worker::new(&config, folders, state).watch(wake, signals);
            }
            serve(config, folders, state)
        }
        Action::Doctor
        | Action::Render { .. }
        | Action::LaunchAgent { .. }
        | Action::Setup { .. }
        | Action::Credentials { .. } => unreachable!(),
    }
}

fn serve(config: Config, folders: Folders, state: State) -> Result<()> {
    let credentials = credentials::load(&config)?;
    let (wake, signals) = std::sync::mpsc::sync_channel(1);
    let router = dav_server::router(&config, &folders, credentials, wake.clone())?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(16)
        .build()?;
    let listen = config.listen;
    runtime.block_on(async {
        let listener = tokio::net::TcpListener::bind(listen)
            .await
            .with_context(|| format!("Listen on {listen}"))?;
        let (exit, worker) = tokio::sync::oneshot::channel();
        thread::Builder::new()
            .name("notability-processor".into())
            .spawn(move || {
                let result = pipeline::Worker::new(&config, folders, state).watch(wake, signals);
                let _ = exit.send(result);
            })?;
        println!("WebDAV and processor are ready at {listen}.");
        tokio::select! {
            result = dav_server::serve(listener, router) => result,
            result = worker => result.context("Folder worker exited unexpectedly")?,
            _ = tokio::signal::ctrl_c() => Ok(()),
        }
    })
}

fn write_launch_agent(
    config_path: &std::path::Path,
    config: &Config,
    output: &std::path::Path,
    executable: Option<&std::path::Path>,
) -> Result<()> {
    use plist::{Dictionary, Value};
    use std::io::Write;

    state::private_directory(&config.state_dir)?;
    let executable = match executable {
        Some(path) => std::path::absolute(path)?,
        None => std::env::current_exe()?,
    };
    ensure!(executable.is_file(), "Installed executable is missing");
    let config_path = config_path.canonicalize()?;
    let standard_error = config.state_dir.join("service-error.log");
    let standard_output = config.state_dir.join("service.log");
    let path = |path: &std::path::Path| -> Result<Value> {
        Ok(Value::String(
            path.to_str()
                .context("LaunchAgent paths must be UTF-8")?
                .to_owned(),
        ))
    };
    let mut definition = Dictionary::new();
    definition.insert(
        "Label".into(),
        Value::String("local.homelab.notability-mcp.ingest".into()),
    );
    definition.insert(
        "ProgramArguments".into(),
        Value::Array(vec![
            path(&executable)?,
            Value::String("--config".into()),
            path(&config_path)?,
            Value::String("run".into()),
        ]),
    );
    definition.insert("RunAtLoad".into(), Value::Boolean(true));
    definition.insert("KeepAlive".into(), Value::Boolean(true));
    definition.insert("ThrottleInterval".into(), Value::Integer(30.into()));
    definition.insert("StandardErrorPath".into(), path(&standard_error)?);
    definition.insert("StandardOutPath".into(), path(&standard_output)?);
    definition.insert("ProcessType".into(), Value::String("Background".into()));
    let mut bytes = Vec::new();
    Value::Dictionary(definition).to_writer_xml(&mut bytes)?;
    std::fs::File::create_new(output)?.write_all(&bytes)?;
    Ok(())
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Error: {error:#}");
            ExitCode::FAILURE
        }
    }
}
