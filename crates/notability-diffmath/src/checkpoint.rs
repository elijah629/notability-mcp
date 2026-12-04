use std::{
    cell::RefCell,
    collections::BTreeMap,
    fs::{self, File},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use burn::{
    prelude::*,
    tensor::{DType, Distribution, FloatDType, Gradients},
};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};

pub const LATEST: &str = "latest.safetensors";

pub fn last(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.join(LATEST)
    } else {
        path.to_owned()
    }
}

pub struct Archive(Vec<u8>);

impl Archive {
    pub fn open(path: &Path) -> Result<Self> {
        let path = last(path);
        Ok(Self(fs::read(&path).with_context(|| {
            format!("read checkpoint {}", path.display())
        })?))
    }

    pub fn tensors(&self) -> Result<SafeTensors<'_>> {
        Ok(SafeTensors::deserialize(&self.0)?)
    }
}

pub struct Entry {
    dtype: Dtype,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

impl Entry {
    pub fn bytes(bytes: Vec<u8>) -> Self {
        Self {
            dtype: Dtype::U8,
            shape: vec![bytes.len()],
            bytes,
        }
    }

    pub fn counter(value: i64) -> Self {
        Self {
            dtype: Dtype::I64,
            shape: vec![1],
            bytes: value.to_le_bytes().to_vec(),
        }
    }

    pub fn float<const D: usize>(tensor: Tensor<D>) -> Result<Self> {
        Self::float_as(tensor.clone(), tensor.dims().to_vec())
    }

    pub fn float_as<const D: usize>(tensor: Tensor<D>, shape: Vec<usize>) -> Result<Self> {
        Self::float_data(tensor.try_into_data_as::<f32>()?, shape)
    }

    pub fn float_data(data: TensorData, shape: Vec<usize>) -> Result<Self> {
        ensure!(data.dtype() == DType::F32, "expected FP32 checkpoint data");
        Ok(Self {
            dtype: Dtype::F32,
            shape,
            bytes: data.as_bytes().to_vec(),
        })
    }

    fn view(&self) -> Result<TensorView<'_>> {
        Ok(TensorView::new(
            self.dtype,
            self.shape.clone(),
            &self.bytes,
        )?)
    }
}

pub fn save(path: &Path, entries: Vec<(String, Entry)>) -> Result<()> {
    let directory = path
        .parent()
        .context("checkpoint has no parent directory")?;
    let temporary = tempfile::NamedTempFile::new_in(directory)?;
    let views = entries
        .iter()
        .map(|(key, entry)| Ok((key, entry.view()?)))
        .collect::<Result<Vec<_>>>()?;
    safetensors::tensor::serialize_to_file(views, None, temporary.path())?;
    temporary.as_file().sync_all()?;
    temporary
        .persist(path)
        .with_context(|| format!("publish {}", path.display()))?;
    File::open(directory)?.sync_all()?;
    Ok(())
}

pub fn export_inference(path: &Path, archive: &SafeTensors<'_>, manifest: &[u8]) -> Result<()> {
    let directory = path.parent().filter(|path| !path.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let temporary = tempfile::NamedTempFile::new_in(directory)?;
    let mut views = archive.tensors();
    views.retain(|(name, _)| {
        matches!(name.as_str(), "manifest" | "latent.mean" | "latent.std")
            || name.starts_with("model.")
            || name.starts_with("vae.")
    });
    for (name, view) in &mut views {
        if name == "manifest" {
            *view = TensorView::new(Dtype::U8, vec![manifest.len()], manifest)?;
        }
    }
    safetensors::tensor::serialize_to_file(views, None, temporary.path())?;
    temporary.as_file().sync_all()?;
    temporary.persist(path).with_context(|| format!("publish {}", path.display()))?;
    File::open(directory)?.sync_all()?;
    Ok(())
}

/// Replace only the manifest, preserving all model and optimizer tensor bytes.
pub fn replace_manifest(path: &Path, archive: &SafeTensors<'_>, manifest: &[u8]) -> Result<()> {
    let directory = path.parent().context("checkpoint has no parent directory")?;
    let temporary = tempfile::NamedTempFile::new_in(directory)?;
    let mut views = archive.tensors();
    ensure!(views.iter().any(|(name, _)| name == "manifest"), "missing manifest");
    for (name, view) in &mut views {
        if name == "manifest" {
            *view = TensorView::new(Dtype::U8, vec![manifest.len()], manifest)?;
        }
    }
    safetensors::tensor::serialize_to_file(views, None, temporary.path())?;
    temporary.as_file().sync_all()?;
    temporary.persist(path).with_context(|| format!("publish {}", path.display()))?;
    File::open(directory)?.sync_all()?;
    Ok(())
}

pub fn float<const D: usize>(
    archive: &SafeTensors<'_>,
    name: &str,
    shape: [usize; D],
    device: &Device,
) -> Result<Tensor<D>> {
    let view = archive
        .tensor(name)
        .with_context(|| format!("read {name}"))?;
    ensure!(
        view.dtype() == Dtype::F32 && view.shape() == shape,
        "invalid tensor {name}"
    );
    Ok(Tensor::from_data(
        TensorData::from_bytes_vec(view.data().to_vec(), shape, DType::F32),
        device,
    ))
}

pub fn flat(
    archive: &SafeTensors<'_>,
    name: &str,
    shape: &[usize],
    device: &Device,
) -> Result<Tensor<1>> {
    let view = archive
        .tensor(name)
        .with_context(|| format!("read {name}"))?;
    ensure!(
        view.dtype() == Dtype::F32 && view.shape() == shape,
        "invalid tensor {name}"
    );
    Ok(Tensor::from_data(
        TensorData::from_bytes_vec(
            view.data().to_vec(),
            [shape.iter().product::<usize>()],
            DType::F32,
        ),
        device,
    ))
}

pub struct Parameter {
    pub shape: Vec<usize>,
    pub value: Tensor<1>,
}

pub struct Parameters<'a> {
    pub values: RefCell<BTreeMap<String, Parameter>>,
    archive: Option<&'a SafeTensors<'a>>,
    prefix: &'static str,
    device: Device,
}

enum GradientWork<'a> {
    Collect(&'a mut Gradients),
    Finish(&'a mut BTreeMap<String, Tensor<1>>),
}

type Gradient = Box<dyn FnMut(GradientWork<'_>)>;

/// The model holds reusable autodiff leaves for one optimizer update. The
/// archive and optimizer only see the original FP32 parameter names and shapes.
pub struct ModelWeights<'p, 'a> {
    master: &'p Parameters<'a>,
    bindings: Option<RefCell<Vec<Gradient>>>,
    pub dtype: FloatDType,
}

impl<'p, 'a> ModelWeights<'p, 'a> {
    pub fn new(master: &'p Parameters<'a>, train: bool, bf16: bool) -> Self {
        Self {
            master,
            bindings: train.then(RefCell::default),
            dtype: if bf16 {
                FloatDType::BF16
            } else {
                FloatDType::F32
            },
        }
    }

    pub fn get<const D: usize>(
        &self,
        name: &str,
        shape: [usize; D],
        init: Init,
    ) -> Result<Tensor<D>> {
        Ok(
            self.bind(self.master.get(name, shape, init)?, [name], |gradient| {
                [gradient.flatten(0, -1)]
            }),
        )
    }

    pub fn raw<const D: usize>(
        &self,
        name: &str,
        shape: [usize; D],
        init: Init,
    ) -> Result<Tensor<D>> {
        self.master.get(name, shape, init)
    }

    pub fn bind<const D: usize, const N: usize>(
        &self,
        value: Tensor<D>,
        names: [&str; N],
        unpack: impl Fn(Tensor<D>) -> [Tensor<1>; N] + 'static,
    ) -> Tensor<D> {
        let Some(bindings) = &self.bindings else {
            return value;
        };
        let value = value.autodiff().require_grad();
        let leaf = value.clone();
        let names = names.map(|name| name.strip_prefix("model.").unwrap_or(name).to_owned());
        let mut accumulated = None;
        bindings.borrow_mut().push(Box::new(move |work| match work {
            GradientWork::Collect(grads) => {
                if let Some(gradient) = leaf.grad_remove(grads) {
                    let gradient = gradient.cast(FloatDType::F32);
                    accumulated = Some(match accumulated.take() {
                        Some(previous) => previous + gradient,
                        None => gradient,
                    });
                }
            }
            GradientWork::Finish(total) => {
                if let Some(gradient) = accumulated.take() {
                    for (name, gradient) in names.iter().zip(unpack(gradient)) {
                        let gradient = match total.remove(name) {
                            Some(previous) => previous + gradient,
                            None => gradient,
                        };
                        total.insert(name.clone(), gradient);
                    }
                }
            }
        }));
        value
    }

    pub fn accumulate(&self, mut gradients: Gradients) {
        for binding in self
            .bindings
            .as_ref()
            .expect("training weights")
            .borrow_mut()
            .iter_mut()
        {
            binding(GradientWork::Collect(&mut gradients));
        }
    }

    pub fn finish(&self) -> BTreeMap<String, Tensor<1>> {
        let mut total = BTreeMap::new();
        for binding in self
            .bindings
            .as_ref()
            .expect("training weights")
            .borrow_mut()
            .iter_mut()
        {
            binding(GradientWork::Finish(&mut total));
        }
        total
    }
}

#[derive(Clone, Copy)]
pub enum Init {
    Zero,
    One,
    Normal,
    Uniform(usize),
}

impl<'a> Parameters<'a> {
    pub fn new(
        archive: Option<&'a SafeTensors<'a>>,
        prefix: &'static str,
        device: &Device,
    ) -> Self {
        Self {
            values: RefCell::new(BTreeMap::new()),
            archive,
            prefix,
            device: device.clone().without_autodiff(),
        }
    }

    pub fn inference(&self) -> Parameters<'static> {
        let values = self
            .values
            .borrow()
            .iter()
            .map(|(name, value)| {
                (
                    name.clone(),
                    Parameter {
                        shape: value.shape.clone(),
                        value: value.value.clone().without_autodiff(),
                    },
                )
            })
            .collect();
        Parameters {
            values: RefCell::new(values),
            archive: None,
            prefix: self.prefix,
            device: self.device.clone().without_autodiff(),
        }
    }

    pub fn get<const D: usize>(
        &self,
        name: &str,
        shape: [usize; D],
        init: Init,
    ) -> Result<Tensor<D>> {
        let name = name.strip_prefix("model.").unwrap_or(name);
        let mut values = self.values.borrow_mut();
        if let Some(parameter) = values.get(name) {
            ensure!(
                parameter.shape == shape,
                "invalid parameter shape for {name}"
            );
            return Ok(parameter.value.clone().reshape(shape));
        }
        let flat_shape = [shape.iter().product::<usize>()];
        let value = if let Some(archive) = self.archive {
            flat(
                archive,
                &format!("{}.{name}", self.prefix),
                &shape,
                &self.device,
            )?
        } else {
            match init {
                Init::Zero => Tensor::zeros(flat_shape, &self.device),
                Init::One => Tensor::ones(flat_shape, &self.device),
                Init::Normal => {
                    Tensor::random(flat_shape, Distribution::Normal(0., 1.), &self.device)
                }
                Init::Uniform(fan) => {
                    let bound = (fan as f64).sqrt().recip();
                    Tensor::random(
                        flat_shape,
                        Distribution::Uniform(-bound, bound),
                        &self.device,
                    )
                }
            }
        };
        let result = value.clone().reshape(shape);
        values.insert(
            name.to_owned(),
            Parameter {
                shape: shape.to_vec(),
                value,
            },
        );
        Ok(result)
    }

    pub fn entries(&self, prefix: &str) -> Result<Vec<(String, Entry)>> {
        self.values
            .borrow()
            .iter()
            .map(|(name, value)| {
                Ok((
                    format!("{prefix}.{name}"),
                    Entry::float_as(value.value.clone(), value.shape.clone())?,
                ))
            })
            .collect()
    }
}
