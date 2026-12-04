use anyhow::{Result, ensure};
use plist::{Dictionary, Uid, Value};

pub(crate) struct Tree(Value);

impl Tree {
    pub fn dict() -> Self {
        Self(Value::Dictionary(Dictionary::new()))
    }

    pub fn insert(&mut self, key: &str, value: Self) {
        self.0.as_dictionary_mut().unwrap().insert(key.into(), value.0);
    }

    pub fn array(values: impl IntoIterator<Item = Self>) -> Self {
        Self(Value::Array(values.into_iter().map(|value| value.0).collect()))
    }

    pub fn string(value: &str) -> Result<Self> {
        ensure!(!value.contains('\0'), "Text contains a NUL character");
        Ok(Self(Value::String(value.to_owned())))
    }

    pub fn int(value: i64) -> Self {
        Self(Value::Integer(value.into()))
    }

    pub fn real(value: f64) -> Self {
        Self(Value::Real(value))
    }

    pub fn boolean(value: bool) -> Self {
        Self(Value::Boolean(value))
    }

    pub fn data(value: &[u8]) -> Self {
        Self(Value::Data(value.to_owned()))
    }

    pub fn uid(value: u64) -> Self {
        Self(Value::Uid(Uid::new(value)))
    }

    pub fn uid_value(&self) -> u64 {
        self.0.as_uid().unwrap().get()
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        self.0.to_writer_binary(&mut bytes)?;
        Ok(bytes)
    }
}
