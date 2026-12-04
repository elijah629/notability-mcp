//! Explicit job handles, independent of MCP sessions. A restart interrupts active jobs.
use std::{fs, io::Write, path::{Path,PathBuf}};
use anyhow::{Result, ensure};
use serde_json::{Value,json};
use crate::{config::Config,library};

fn directory(config: &Config,id: &str) -> Result<PathBuf> {
    ensure!(id.len()==32 && id.bytes().all(|b| b.is_ascii_hexdigit()),"Invalid job ID");
    let dir = config.output.join(id);
    ensure!(!library::expired(&dir,config.export_retention_seconds)?,"Job expired");
    library::resolve(&dir,Path::new("job.json"))?;
    Ok(dir)
}
fn publish(dir: &Path,value: &Value) -> Result<()> {
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    serde_json::to_writer(&mut tmp,value)?;
    tmp.flush()?;
    tmp.as_file().sync_all()?;
    tmp.persist(dir.join("job.json"))?;
    Ok(())
}
pub fn start(config: &Config,boot: &str) -> Result<String> {
    library::artifact(config,|stage| publish(stage,&json!({"status":"pending","boot":boot})))
}
pub fn finish(config: &Config,id: &str,boot: &str,result: Result<Value>) -> Result<()> {
    let dir = directory(config,id)?;
    let value = match result {
        Ok(result) => json!({"status":"completed","boot":boot,"result":result}),
        Err(error) => { eprintln!("Composition failed: {error:#}"); json!({"status":"failed","boot":boot,"error":error.to_string()}) }
    };
    publish(&dir,&value)
}
pub fn get(config: &Config,id: &str,boot: &str) -> Result<Value> {
    let dir = directory(config,id)?;
    let mut value: Value = serde_json::from_slice(&fs::read(dir.join("job.json"))?)?;
    if value["status"]=="pending" {
        if value["boot"].as_str()!=Some(boot) {
            value["status"]=json!("interrupted");
        } else {
            value["poll_after_seconds"]=json!(3);
        }
    }
    if let Some(obj)=value.as_object_mut() { obj.remove("boot"); }
    value["job_id"]=json!(id);
    Ok(value)
}
