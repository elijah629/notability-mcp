use std::{
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};

use crate::{audio::hash_bytes, config::Config, state::private_directory};

fn service(config: &Config) -> String {
    let digest = hash_bytes(config.keychain_root().as_os_str().as_encoded_bytes());
    format!(
        "local.homelab.notability-agentic-sync.keychain.{}",
        &digest[..16]
    )
}

fn fetch_password(service: &str, user: &str) -> Result<Vec<u8>> {
    let output = Command::new("/usr/bin/security")
        .args(["find-generic-password", "-s", service, "-a", user, "-w"])
        .stdin(Stdio::null())
        .output()
        .context("Read macOS Keychain")?;
    ensure!(
        output.status.success(),
        "Keychain credential for {user} is unavailable"
    );
    let bytes = output.stdout.strip_suffix(b"\n").unwrap_or(&output.stdout);
    ensure!(
        bytes.len() == 43
            && URL_SAFE_NO_PAD
                .decode(bytes)
                .is_ok_and(|decoded| decoded.len() == 32),
        "Keychain returned a malformed credential for {user}"
    );
    Ok(bytes.to_vec())
}

fn set_password(service: &str, user: &str, password: &str) -> Result<()> {
    // The macOS tool is the trusted Keychain application across binary upgrades.
    // Its command interpreter reads the generated, URL-safe secret from stdin.
    let mut child = Command::new("/usr/bin/security")
        .args(["-q", "-i"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    let mut input = child.stdin.take().context("Open Keychain input")?;
    writeln!(
        input,
        "add-generic-password -U -s {service} -a {user} -T /usr/bin/security -w {password}"
    )?;
    drop(input);
    ensure!(
        child.wait()?.success() && fetch_password(service, user)? == password.as_bytes(),
        "Could not save macOS Keychain credential for {user}"
    );
    Ok(())
}

pub fn load(config: &Config) -> Result<Vec<u8>> {
    fetch_password(&service(config), &config.backup_user)
}

fn password() -> Result<String> {
    let mut bytes = [0_u8; 32];
    getrandom::fill(&mut bytes)
        .map_err(|error| anyhow::anyhow!("Generate WebDAV password: {error}"))?;
    Ok(URL_SAFE_NO_PAD.encode(bytes))
}

pub fn initialize(config: &Config) -> Result<()> {
    ensure!(
        config.keychain_root() == config.root_dir,
        "Shared WebDAV credentials must be managed by their original configuration"
    );
    let service = service(config);
    let user = &config.backup_user;
    if fetch_password(&service, user).is_err() {
        set_password(&service, user, &password()?)?;
    }
    Ok(())
}

pub fn setup(
    file: &Path,
    root: PathBuf,
    listen: std::net::SocketAddr,
    username: String,
) -> Result<()> {
    ensure!(
        listen.ip().is_loopback() && listen.port() > 0,
        "Use a loopback address with a fixed port"
    );
    let file = std::path::absolute(file)?;
    ensure!(
        !file.exists(),
        "Config already exists at {}",
        file.display()
    );
    let support = file.parent().context("Missing config directory")?;
    private_directory(support)?;
    let library = notability_library::Library::open(&root)?;
    let config = Config::new(library.root.clone(), library.state, listen, username);
    config.validate_user()?;
    let root = if support.canonicalize()? == library.root {
        PathBuf::from(".")
    } else {
        library.root
    };
    let root = root.to_str().context("library path is not valid UTF-8")?;
    let settings = toml::toml! {
        [library]
        root = (root)
        [ingest]
        listen = (listen.to_string())
        backup_user = (config.backup_user.clone())
    };
    let mut temporary = tempfile::NamedTempFile::new_in(support)?;
    temporary.write_all(toml::to_string_pretty(&settings)?.as_bytes())?;
    temporary.as_file().sync_all()?;

    let service = service(&config);
    let user = &config.backup_user;
    set_password(&service, user, &password()?)?;
    if let Err(error) = temporary.persist_noclobber(&file) {
        let _ = Command::new("/usr/bin/security")
            .args(["delete-generic-password", "-s", &service, "-a", user])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        return Err(error.into());
    }
    println!(
        "Configured {} with a fresh Keychain credential.",
        file.display()
    );
    Ok(())
}

pub fn show(config: &Config, copy: bool) -> Result<()> {
    let user = &config.backup_user;
    let pass = load(config)?;
    println!("Local URL http://{}/\nUsername {user}", config.listen);
    if copy {
        let mut output = Command::new("/usr/bin/pbcopy")
            .stdin(Stdio::piped())
            .spawn()?;
        output
            .stdin
            .take()
            .context("Open clipboard")?
            .write_all(&pass)?;
        ensure!(output.wait()?.success(), "Could not copy the password");
        println!("Password copied to the clipboard.");
    } else {
        println!("Password {}", std::str::from_utf8(&pass)?);
    }
    Ok(())
}
