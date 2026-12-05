//! Seleção de modelos do NeuroSym: registro (`models.toml` ou autodescoberta), resolução a partir
//! das flags do CLI e inspeção do `config.json`. Sem dependência de `ns-llm`, então serve ao CLI
//! e, depois, ao app (GPUI): `ModelRegistry::load` + `list` + `resolve`.
//!
//! Ordem de resolução (`resolve`):
//! 1. `--rwkv-dir <caminho>`: caminho explícito (compatível com o uso atual);
//! 2. `--model <nome|caminho>`: nome do registro, ou um diretório existente;
//! 3. `default = "<nome>"` do `models.toml`;
//! 4. se o registro tiver um único modelo, usa ele; senão, erro com a lista de opções.
//!
//! Registro (`--models-file`, `$NS_MODELS_FILE`, `./models.toml` ou `artifacts/models.toml`):
//! caminhos relativos em `dir` valem a partir da pasta do próprio `models.toml`. Sem arquivo, os
//! diretórios de `artifacts/` com `config.json` + `model.safetensors` entram sozinhos.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::{Args as ClapArgs, ValueEnum};
use serde::{Deserialize, Serialize};

/// Política de quantização dos pesos (equivale a `NS_WEIGHT_QUANT`, mas por modelo).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum QuantChoice {
    /// 8 bits em todas as matrizes.
    #[value(name = "w8")]
    W8,
    /// 4 bits em matrizes >= 512k pesos.
    #[value(name = "q4")]
    Q4,
    /// 4 bits só em matrizes >= 1M pesos (`cm.key`, `head`); time-mixing em W8.
    #[value(name = "q4_large", alias = "q4-large")]
    Q4Large,
    /// 4 bits em todas as matrizes.
    #[value(name = "q4_all", alias = "q4-all")]
    Q4All,
}

impl QuantChoice {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::W8 => "w8",
            Self::Q4 => "q4",
            Self::Q4Large => "q4_large",
            Self::Q4All => "q4_all",
        }
    }
}

#[cfg(feature = "custom-rwkv")]
impl From<QuantChoice> for ns_llm::quant::WeightQuant {
    fn from(choice: QuantChoice) -> Self {
        match choice {
            QuantChoice::W8 => Self::W8,
            QuantChoice::Q4 => Self::Q4,
            QuantChoice::Q4Large => Self::Q4Large,
            QuantChoice::Q4All => Self::Q4All,
        }
    }
}

impl fmt::Display for QuantChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Como o registro se encontra em disco.
#[derive(Debug, Deserialize, Default)]
struct Manifest {
    default: Option<String>,
    #[serde(default)]
    models: BTreeMap<String, ManifestEntry>,
}

#[derive(Debug, Deserialize)]
struct ManifestEntry {
    label: Option<String>,
    dir: PathBuf,
    quant: Option<QuantChoice>,
    /// Esconde o modelo de `models list` (continua selecionável por nome).
    #[serde(default)]
    hidden: bool,
}

/// Modelo registrado.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelSpec {
    pub name: String,
    pub label: String,
    pub dir: PathBuf,
    pub quant: Option<QuantChoice>,
    pub hidden: bool,
}

/// Resultado final da escolha: o que o carregador precisa.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ResolvedModel {
    pub name: String,
    pub dir: PathBuf,
    /// `None` = deixa a biblioteca decidir (`NS_WEIGHT_QUANT` ou W8).
    pub quant: Option<QuantChoice>,
}

/// Dados lidos do `config.json` do modelo (sem carregar pesos).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelInfo {
    pub d_model: usize,
    pub n_layers: usize,
    pub vocab_size: usize,
    /// `isa_ptr_dim > 0`: o checkpoint tem as cabeças ISA (modo `isa`); senão, JSON + gramática.
    pub isa: bool,
    pub moe_experts: usize,
    pub safetensors_bytes: u64,
}

impl ModelInfo {
    #[must_use]
    pub const fn mode(&self) -> &'static str {
        if self.isa { "isa" } else { "json" }
    }

    #[must_use]
    pub fn safetensors_mib(&self) -> f64 {
        self.safetensors_bytes as f64 / (1024.0 * 1024.0)
    }

    /// Lê `config.json` e o tamanho de `model.safetensors` em `dir`.
    ///
    /// # Errors
    ///
    /// Erro se o diretório não tiver `config.json` ou `model.safetensors`, ou se o JSON for inválido.
    pub fn inspect(dir: &Path) -> Result<Self> {
        #[derive(Deserialize)]
        struct Cfg {
            d_model: usize,
            n_layers: usize,
            vocab_size: usize,
            #[serde(default)]
            isa_ptr_dim: usize,
            #[serde(default)]
            moe_num_experts: usize,
        }

        let cfg_path = dir.join("config.json");
        let text = std::fs::read_to_string(&cfg_path)
            .with_context(|| format!("não achei '{}'", cfg_path.display()))?;
        let cfg: Cfg = serde_json::from_str(&text)
            .with_context(|| format!("config.json inválido em '{}'", dir.display()))?;
        let weights = dir.join("model.safetensors");
        let safetensors_bytes = std::fs::metadata(&weights)
            .with_context(|| format!("não achei '{}'", weights.display()))?
            .len();

        Ok(Self {
            d_model: cfg.d_model,
            n_layers: cfg.n_layers,
            vocab_size: cfg.vocab_size,
            isa: cfg.isa_ptr_dim > 0,
            moe_experts: cfg.moe_num_experts,
            safetensors_bytes,
        })
    }
}

/// Registro de modelos disponíveis.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelRegistry {
    models: Vec<ModelSpec>,
    default: Option<String>,
    source: Option<PathBuf>,
}

impl ModelRegistry {
    /// Carrega o registro. `explicit` (flag `--models-file`) tem prioridade; depois
    /// `$NS_MODELS_FILE`, `./models.toml`, `artifacts/models.toml`; sem arquivo, autodescobre
    /// os modelos de `artifacts/`.
    ///
    /// # Errors
    ///
    /// Erro se um manifesto escolhido explicitamente não existir ou for inválido.
    pub fn load(explicit: Option<&Path>) -> Result<Self> {
        if let Some(path) = explicit {
            return Self::from_file(path);
        }
        if let Some(env_path) = std::env::var_os("NS_MODELS_FILE").filter(|v| !v.is_empty()) {
            return Self::from_file(Path::new(&env_path));
        }
        for candidate in ["models.toml", "artifacts/models.toml"] {
            let path = Path::new(candidate);
            if path.is_file() {
                return Self::from_file(path);
            }
        }
        Ok(Self::discover(Path::new("artifacts")))
    }

    /// Lê um `models.toml`.
    ///
    /// # Errors
    ///
    /// Erro de leitura/parse, ou `default` apontando para um modelo inexistente.
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("não consegui ler '{}'", path.display()))?;
        let manifest: Manifest = toml::from_str(&text)
            .with_context(|| format!("manifesto inválido em '{}'", path.display()))?;
        let base = path.parent().unwrap_or_else(|| Path::new("."));

        let models: Vec<ModelSpec> = manifest
            .models
            .into_iter()
            .map(|(name, e)| ModelSpec {
                label: e.label.unwrap_or_else(|| name.clone()),
                dir: if e.dir.is_absolute() {
                    e.dir
                } else {
                    base.join(e.dir)
                },
                quant: e.quant,
                hidden: e.hidden,
                name,
            })
            .collect();

        if let Some(default) = &manifest.default
            && !models.iter().any(|m| &m.name == default)
        {
            bail!(
                "'default = \"{default}\"' em '{}' não existe em [models]",
                path.display()
            );
        }
        Ok(Self {
            models,
            default: manifest.default,
            source: Some(path.to_path_buf()),
        })
    }

    /// Sem manifesto: cada subpasta de `root` com `config.json` + `model.safetensors` vira um modelo.
    #[must_use]
    pub fn discover(root: &Path) -> Self {
        let mut models = Vec::new();
        if let Ok(entries) = std::fs::read_dir(root) {
            for entry in entries.flatten() {
                let dir = entry.path();
                if dir.join("config.json").is_file() && dir.join("model.safetensors").is_file() {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    models.push(ModelSpec {
                        label: name.clone(),
                        name,
                        dir,
                        quant: None,
                        hidden: false,
                    });
                }
            }
        }
        models.sort_by(|a, b| a.name.cmp(&b.name));
        Self {
            models,
            default: None,
            source: None,
        }
    }

    /// Modelos visíveis (sem `hidden`).
    pub fn list(&self) -> impl Iterator<Item = &ModelSpec> {
        self.models.iter().filter(|m| !m.hidden)
    }

    #[must_use]
    pub fn get(&self, name: &str) -> Option<&ModelSpec> {
        self.models.iter().find(|m| m.name == name)
    }

    #[must_use]
    pub fn default_name(&self) -> Option<&str> {
        self.default.as_deref()
    }

    #[must_use]
    pub fn source(&self) -> Option<&Path> {
        self.source.as_deref()
    }

    fn names(&self) -> String {
        let names: Vec<&str> = self.list().map(|m| m.name.as_str()).collect();
        if names.is_empty() {
            "(nenhum)".to_owned()
        } else {
            names.join(", ")
        }
    }

    /// Escolhe o modelo a partir das flags.
    ///
    /// # Errors
    ///
    /// Erro se o nome não existir, o diretório não tiver `config.json`, ou não houver modelo
    /// padrão e a escolha for ambígua.
    pub fn resolve(&self, args: &ModelArgs) -> Result<ResolvedModel> {
        let quant_flag = args.quant;

        // 1. caminho explícito
        if let Some(dir) = &args.rwkv_dir {
            return Self::from_dir(dir, quant_flag);
        }
        // 2. nome do registro (ou diretório existente)
        if let Some(name) = &args.model {
            if let Some(spec) = self.get(name) {
                return Self::from_spec(spec, quant_flag);
            }
            let as_path = Path::new(name);
            if as_path.join("config.json").is_file() {
                return Self::from_dir(as_path, quant_flag);
            }
            bail!(
                "modelo '{name}' não encontrado. Disponíveis: {}. \
                 Use `models list` para detalhes",
                self.names()
            );
        }
        // 3. padrão do manifesto / modelo único
        if let Some(default) = &self.default
            && let Some(spec) = self.get(default)
        {
            return Self::from_spec(spec, quant_flag);
        }
        let mut visible = self.list();
        if let (Some(only), None) = (visible.next(), visible.next()) {
            return Self::from_spec(only, quant_flag);
        }
        bail!(
            "nenhum modelo escolhido. Use --model <nome>, --rwkv-dir <pasta> ou defina \
             `default` no models.toml. Disponíveis: {}",
            self.names()
        )
    }

    fn from_spec(spec: &ModelSpec, quant_flag: Option<QuantChoice>) -> Result<ResolvedModel> {
        Self::check_dir(&spec.dir)?;
        Ok(ResolvedModel {
            name: spec.name.clone(),
            dir: spec.dir.clone(),
            quant: quant_flag.or(spec.quant),
        })
    }

    fn from_dir(dir: &Path, quant_flag: Option<QuantChoice>) -> Result<ResolvedModel> {
        Self::check_dir(dir)?;
        Ok(ResolvedModel {
            name: dir.file_name().map_or_else(
                || dir.display().to_string(),
                |n| n.to_string_lossy().into_owned(),
            ),
            dir: dir.to_path_buf(),
            quant: quant_flag,
        })
    }

    fn check_dir(dir: &Path) -> Result<()> {
        if !dir.join("config.json").is_file() {
            bail!(
                "'{}' não parece um modelo (falta config.json)",
                dir.display()
            );
        }
        Ok(())
    }
}

/// Flags de escolha de modelo, compartilhadas por `ask` e `chat` (`#[command(flatten)]`).
#[derive(ClapArgs, Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelArgs {
    /// Diretório do modelo (config.json + vocab.bin + model.safetensors)
    #[arg(long)]
    pub rwkv_dir: Option<PathBuf>,

    /// Modelo pelo nome do registro (`models list`) ou por um diretório
    #[arg(long)]
    pub model: Option<String>,

    /// Quantização dos pesos (sobrepõe o models.toml e NS_WEIGHT_QUANT)
    #[arg(long, value_enum)]
    pub quant: Option<QuantChoice>,

    /// Manifesto de modelos (padrão: $NS_MODELS_FILE, ./models.toml ou artifacts/models.toml)
    #[arg(long)]
    pub models_file: Option<PathBuf>,
}

impl ModelArgs {
    /// Carrega o registro e resolve o modelo escolhido.
    ///
    /// # Errors
    ///
    /// Veja [`ModelRegistry::load`] e [`ModelRegistry::resolve`].
    pub fn resolve(&self) -> Result<ResolvedModel> {
        ModelRegistry::load(self.models_file.as_deref())?.resolve(self)
    }
}

/// Linhas de `models list` (texto) para o terminal.
#[must_use]
pub fn render_list(registry: &ModelRegistry) -> String {
    use std::fmt::Write as _;

    let mut out = String::new();
    match registry.source() {
        Some(p) => {
            let _ = writeln!(out, "Registro: {}", p.display());
        }
        None => {
            let _ = writeln!(
                out,
                "Registro: autodescoberta em artifacts/ (sem models.toml)"
            );
        }
    }
    let _ = writeln!(
        out,
        "{:<3} {:<18} {:>6} {:>6} {:<5} {:>9} {:<9} DIR",
        "", "NOME", "d", "camad.", "modo", "MiB disco", "quant"
    );
    for spec in registry.list() {
        let star = if registry.default_name() == Some(spec.name.as_str()) {
            "*"
        } else {
            ""
        };
        let quant = spec.quant.map_or("env/w8", QuantChoice::as_str);
        match ModelInfo::inspect(&spec.dir) {
            Ok(i) => {
                let _ = writeln!(
                    out,
                    "{:<3} {:<18} {:>6} {:>6} {:<5} {:>9.1} {:<9} {}",
                    star,
                    spec.name,
                    i.d_model,
                    i.n_layers,
                    i.mode(),
                    i.safetensors_mib(),
                    quant,
                    spec.dir.display()
                );
            }
            Err(err) => {
                let _ = writeln!(
                    out,
                    "{:<3} {:<18} indisponível: {err:#} ({})",
                    star,
                    spec.name,
                    spec.dir.display()
                );
            }
        }
    }
    out
}

/// JSON de `models list --json` (para o app/GUI).
///
/// # Errors
///
/// Erro de serialização.
pub fn list_json(registry: &ModelRegistry) -> Result<String> {
    #[derive(Serialize)]
    struct Row<'a> {
        #[serde(flatten)]
        spec: &'a ModelSpec,
        default: bool,
        info: Option<ModelInfo>,
        error: Option<String>,
    }
    let rows: Vec<Row<'_>> = registry
        .list()
        .map(|spec| {
            let (info, error) = match ModelInfo::inspect(&spec.dir) {
                Ok(i) => (Some(i), None),
                Err(e) => (None, Some(format!("{e:#}"))),
            };
            Row {
                spec,
                default: registry.default_name() == Some(spec.name.as_str()),
                info,
                error,
            }
        })
        .collect();
    Ok(serde_json::to_string_pretty(&rows)?)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::fs;

    use super::*;

    fn make_model(root: &Path, name: &str, isa_ptr_dim: usize) -> PathBuf {
        let dir = root.join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("config.json"),
            format!(
                r#"{{"vocab_size":65536,"d_model":768,"n_layers":12,"isa_ptr_dim":{isa_ptr_dim}}}"#
            ),
        )
        .unwrap();
        fs::write(dir.join("model.safetensors"), vec![0_u8; 2048]).unwrap();
        dir
    }

    fn args(model: Option<&str>) -> ModelArgs {
        ModelArgs {
            model: model.map(str::to_owned),
            ..ModelArgs::default()
        }
    }

    #[test]
    fn manifest_resolves_name_default_and_relative_dirs() {
        let tmp = tempfile::tempdir().unwrap();
        make_model(tmp.path(), "m01", 64);
        make_model(tmp.path(), "m15", 0);
        let manifest = tmp.path().join("models.toml");
        fs::write(
            &manifest,
            r#"
default = "0.1b"
[models."0.1b"]
label = "RWKV-7 0.1B"
dir = "m01"
quant = "q4_large"
[models."1.5b"]
dir = "m15"
"#,
        )
        .unwrap();

        let reg = ModelRegistry::from_file(&manifest).unwrap();
        assert_eq!(reg.list().count(), 2);

        let by_default = reg.resolve(&args(None)).unwrap();
        assert_eq!(by_default.name, "0.1b");
        assert_eq!(by_default.quant, Some(QuantChoice::Q4Large));
        assert_eq!(by_default.dir, tmp.path().join("m01"));

        let by_name = reg.resolve(&args(Some("1.5b"))).unwrap();
        assert_eq!(by_name.quant, None);

        // --quant ganha do manifesto
        let mut a = args(Some("0.1b"));
        a.quant = Some(QuantChoice::W8);
        assert_eq!(reg.resolve(&a).unwrap().quant, Some(QuantChoice::W8));
    }

    #[test]
    fn rwkv_dir_wins_and_unknown_name_lists_options() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = make_model(tmp.path(), "solto", 64);
        let reg = ModelRegistry::default();

        let a = ModelArgs {
            rwkv_dir: Some(dir.clone()),
            ..ModelArgs::default()
        };
        assert_eq!(reg.resolve(&a).unwrap().name, "solto");

        let err = reg.resolve(&args(Some("nada"))).unwrap_err().to_string();
        assert!(
            err.contains("não encontrado") && err.contains("(nenhum)"),
            "{err}"
        );
    }

    #[test]
    fn model_flag_accepts_existing_directory() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = make_model(tmp.path(), "caminho", 64);
        let reg = ModelRegistry::default();
        let r = reg.resolve(&args(Some(dir.to_str().unwrap()))).unwrap();
        assert_eq!(r.dir, dir);
    }

    #[test]
    fn discovery_finds_models_and_single_model_is_implicit_default() {
        let tmp = tempfile::tempdir().unwrap();
        make_model(tmp.path(), "rwkv7_a", 64);
        fs::create_dir_all(tmp.path().join("lixo")).unwrap(); // sem config.json: ignorado
        let reg = ModelRegistry::discover(tmp.path());
        assert_eq!(reg.list().count(), 1);
        assert_eq!(reg.resolve(&args(None)).unwrap().name, "rwkv7_a");

        make_model(tmp.path(), "rwkv7_b", 0);
        let reg = ModelRegistry::discover(tmp.path());
        let err = reg.resolve(&args(None)).unwrap_err().to_string();
        assert!(err.contains("rwkv7_a") && err.contains("rwkv7_b"), "{err}");
    }

    #[test]
    fn bad_default_and_missing_files_are_reported() {
        let tmp = tempfile::tempdir().unwrap();
        let manifest = tmp.path().join("models.toml");
        fs::write(&manifest, "default = \"x\"\n[models.y]\ndir = \"y\"\n").unwrap();
        let err = ModelRegistry::from_file(&manifest).unwrap_err().to_string();
        assert!(err.contains("default"), "{err}");

        let err = ModelInfo::inspect(&tmp.path().join("nao_existe"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("config.json"), "{err}");
    }

    #[test]
    fn inspect_reports_isa_mode_and_list_outputs() {
        let tmp = tempfile::tempdir().unwrap();
        make_model(tmp.path(), "isa", 64);
        make_model(tmp.path(), "base", 0);
        let reg = ModelRegistry::discover(tmp.path());

        let isa = ModelInfo::inspect(&tmp.path().join("isa")).unwrap();
        assert_eq!(isa.mode(), "isa");
        assert_eq!(
            ModelInfo::inspect(&tmp.path().join("base")).unwrap().mode(),
            "json"
        );

        let text = render_list(&reg);
        assert!(
            text.contains("isa") && text.contains("base") && text.contains("768"),
            "{text}"
        );
        let json: serde_json::Value = serde_json::from_str(&list_json(&reg).unwrap()).unwrap();
        assert_eq!(json.as_array().unwrap().len(), 2);
        assert_eq!(json[0]["info"]["d_model"], 768);
    }
}
