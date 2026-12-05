//! Seleção e inspeção de modelos do NeuroSym (`models.toml` ou autodescoberta).
//!
//! Módulo puro de domínio (sem `clap`, `anyhow` ou `ns-llm`), compartilhado entre
//! o `ns-cli` e futuras interfaces desktop (GPUI).
//!
//! Ordem de resolução ([`ModelRegistry::resolve`]):
//! 1. `rwkv_dir`: caminho explícito;
//! 2. `model`: nome no registro ou caminho de um diretório com `config.json`;
//! 3. `default = "<nome>"` no `models.toml`;
//! 4. modelo único visível no registro; caso contrário, erro listando as opções.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Erros de carregamento, inspeção ou resolução no registro de modelos.
#[derive(Debug, Error)]
pub enum ModelRegistryError {
    #[error("failed to read '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("invalid manifest in '{path}': {source}")]
    InvalidManifest {
        path: PathBuf,
        #[source]
        source: toml::de::Error,
    },

    #[error("invalid config.json in '{dir}': {source}")]
    InvalidConfig {
        dir: PathBuf,
        #[source]
        source: serde_json::Error,
    },

    #[error("default model '{default}' in '{path}' does not exist under [models]")]
    InvalidDefault { default: String, path: PathBuf },

    #[error("missing required model file '{path}'")]
    MissingModelFile { path: PathBuf },

    #[error("model '{name}' not found (available: {available})")]
    ModelNotFound { name: String, available: String },

    #[error("no model selected (available: {available})")]
    NoModelSelected { available: String },
}

/// Política de quantização dos pesos (equivalente a `NS_WEIGHT_QUANT`, por modelo).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantChoice {
    /// 8 bits em todas as matrizes.
    W8,
    /// 4 bits em matrizes >= 512k pesos.
    Q4,
    /// 4 bits só em matrizes >= 1M pesos (`cm.key`, `head`); time-mixing em W8.
    Q4Large,
    /// 4 bits em todas as matrizes.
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

impl fmt::Display for QuantChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for QuantChoice {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "w8" => Ok(Self::W8),
            "q4" => Ok(Self::Q4),
            "q4_large" | "q4-large" => Ok(Self::Q4Large),
            "q4_all" | "q4-all" => Ok(Self::Q4All),
            other => Err(format!(
                "invalid quant choice '{other}' (expected: w8, q4, q4_large, q4_all)"
            )),
        }
    }
}

/// Parâmetros padrão opcionais de geração para o modo chat (sobrescritos por flags/UI).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelChatDefaults {
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub no_think: Option<bool>,
}

/// Formato do `models.toml` em disco.
#[derive(Debug, Deserialize, Default)]
struct Manifest {
    default: Option<String>,
    #[serde(default)]
    models: BTreeMap<String, ManifestEntry>,
}

#[derive(Debug, Deserialize)]
struct ManifestEntry {
    label: Option<String>,
    description: Option<String>,
    dir: PathBuf,
    quant: Option<QuantChoice>,
    /// Esconde o modelo da listagem padrão (continua selecionável pelo nome).
    #[serde(default)]
    hidden: bool,
    #[serde(flatten)]
    chat: ModelChatDefaults,
}

/// Especificação de um modelo cadastrado no registro.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ModelSpec {
    pub name: String,
    pub label: String,
    pub description: Option<String>,
    pub dir: PathBuf,
    pub quant: Option<QuantChoice>,
    pub hidden: bool,
    pub chat: ModelChatDefaults,
}

/// Critérios de busca passados para [`ModelRegistry::resolve`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelQuery {
    pub rwkv_dir: Option<PathBuf>,
    pub model: Option<String>,
    pub quant: Option<QuantChoice>,
}

/// Modelo resolvido e validado, pronto para ser carregado pelo runtime (`ns-llm`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ResolvedModel {
    pub name: String,
    pub label: String,
    pub dir: PathBuf,
    /// `None` deixa a biblioteca decidir (`NS_WEIGHT_QUANT` ou padrão `q4_large`).
    pub quant: Option<QuantChoice>,
    pub chat: ModelChatDefaults,
    pub info: ModelInfo,
}

/// Metadados lidos do `config.json` e do sistema de arquivos sem carregar os pesos em RAM.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelInfo {
    pub d_model: usize,
    pub n_layers: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub vocab_file: String,
    /// `true` quando `isa_ptr_dim > 0` (habilita o agente `ask` em modo ISA).
    pub isa: bool,
    pub moe_experts: usize,
    pub safetensors_bytes: u64,
}

const fn default_head_dim() -> usize {
    64
}

fn default_vocab_file() -> String {
    "vocab.bin".to_owned()
}

impl ModelInfo {
    /// `"isa"` para checkpoints com Dual-Head ISA (agente + chat) ou `"chat"` para modelos base.
    #[must_use]
    pub const fn mode(&self) -> &'static str {
        if self.isa { "isa" } else { "chat" }
    }

    #[must_use]
    pub const fn supports_agent(&self) -> bool {
        self.isa
    }

    #[must_use]
    pub fn safetensors_mib(&self) -> f64 {
        (self.safetensors_bytes as f64) / (1024.0 * 1024.0)
    }

    /// Tamanho fixo do estado recorrente $O(1)$ do RWKV-7 em bytes:
    /// `n_layers * d_model * (head_dim + 2) * 4` (matriz WKV + `x_prev` do TM e CM).
    #[must_use]
    pub const fn state_bytes(&self) -> usize {
        self.n_layers
            .saturating_mul(self.d_model)
            .saturating_mul(self.head_dim.saturating_add(2))
            .saturating_mul(std::mem::size_of::<f32>())
    }

    #[must_use]
    pub fn state_kib(&self) -> f64 {
        (self.state_bytes() as f64) / 1024.0
    }

    /// Lê `config.json`, valida `model.safetensors` e o arquivo de vocabulário em `dir`.
    ///
    /// # Errors
    ///
    /// Retorna erro se faltar `config.json`, `model.safetensors`, o `vocab_file` declarado,
    /// ou se `config.json` não puder ser desserializado.
    pub fn inspect(dir: &Path) -> Result<Self, ModelRegistryError> {
        #[derive(Deserialize)]
        struct Cfg {
            d_model: usize,
            n_layers: usize,
            #[serde(default = "default_head_dim")]
            head_dim: usize,
            vocab_size: usize,
            #[serde(default = "default_vocab_file")]
            vocab_file: String,
            #[serde(default)]
            isa_ptr_dim: usize,
            #[serde(default)]
            moe_num_experts: usize,
        }

        let cfg_path = dir.join("config.json");
        let text = std::fs::read_to_string(&cfg_path).map_err(|source| ModelRegistryError::Io {
            path: cfg_path,
            source,
        })?;
        let cfg: Cfg =
            serde_json::from_str(&text).map_err(|source| ModelRegistryError::InvalidConfig {
                dir: dir.to_path_buf(),
                source,
            })?;

        let weights_path = dir.join("model.safetensors");
        let safetensors_bytes = std::fs::metadata(&weights_path)
            .map_err(|source| ModelRegistryError::Io {
                path: weights_path,
                source,
            })?
            .len();

        let vocab_path = dir.join(&cfg.vocab_file);
        if !vocab_path.is_file() {
            return Err(ModelRegistryError::MissingModelFile { path: vocab_path });
        }

        Ok(Self {
            d_model: cfg.d_model,
            n_layers: cfg.n_layers,
            head_dim: cfg.head_dim.max(1),
            vocab_size: cfg.vocab_size,
            vocab_file: cfg.vocab_file,
            isa: cfg.isa_ptr_dim > 0,
            moe_experts: cfg.moe_num_experts,
            safetensors_bytes,
        })
    }
}

/// Linha pronta para exibição em listas (CLI ou seletor de modelos da GUI).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ModelListRow {
    #[serde(flatten)]
    pub spec: ModelSpec,
    pub default: bool,
    pub info: Option<ModelInfo>,
    pub error: Option<String>,
}

/// Registro de modelos disponíveis para CLI e GUI.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelRegistry {
    models: Vec<ModelSpec>,
    default: Option<String>,
    source: Option<PathBuf>,
}

fn xdg_models_path() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(xdg).join("neuralsym").join("models.toml"));
    }
    std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(|home| {
            PathBuf::from(home)
                .join(".config")
                .join("neuralsym")
                .join("models.toml")
        })
}

impl ModelRegistry {
    /// Carrega o registro seguindo a ordem de prioridade:
    /// 1. `explicit` (ex.: flag `--models-file`);
    /// 2. `$NS_MODELS_FILE`;
    /// 3. `./models.toml` ou `artifacts/models.toml`;
    /// 4. `$XDG_CONFIG_HOME/neuralsym/models.toml` (ou `~/.config/neuralsym/models.toml`);
    /// 5. autodescoberta em `artifacts/`.
    ///
    /// # Errors
    ///
    /// Retorna erro se um manifesto explícito (ou via `$NS_MODELS_FILE`) não existir ou for inválido.
    pub fn load(explicit: Option<&Path>) -> Result<Self, ModelRegistryError> {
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
        if let Some(user_cfg) = xdg_models_path()
            && user_cfg.is_file()
        {
            return Self::from_file(&user_cfg);
        }
        Ok(Self::discover(Path::new("artifacts")))
    }

    /// Lê um manifesto `models.toml`.
    ///
    /// # Errors
    ///
    /// Retorna erro de I/O, erro de sintaxe TOML ou se `default` apontar para um nome inexistente.
    pub fn from_file(path: &Path) -> Result<Self, ModelRegistryError> {
        let text = std::fs::read_to_string(path).map_err(|source| ModelRegistryError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let manifest: Manifest =
            toml::from_str(&text).map_err(|source| ModelRegistryError::InvalidManifest {
                path: path.to_path_buf(),
                source,
            })?;
        let base = path.parent().unwrap_or_else(|| Path::new("."));

        let models: Vec<ModelSpec> = manifest
            .models
            .into_iter()
            .map(|(name, e)| ModelSpec {
                label: e.label.unwrap_or_else(|| name.clone()),
                description: e.description,
                dir: if e.dir.is_absolute() {
                    e.dir
                } else {
                    base.join(e.dir)
                },
                quant: e.quant,
                hidden: e.hidden,
                chat: e.chat,
                name,
            })
            .collect();

        if let Some(default) = &manifest.default
            && !models.iter().any(|m| &m.name == default)
        {
            return Err(ModelRegistryError::InvalidDefault {
                default: default.clone(),
                path: path.to_path_buf(),
            });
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
                        description: None,
                        name,
                        dir,
                        quant: None,
                        hidden: false,
                        chat: ModelChatDefaults::default(),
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

    /// Modelos visíveis (exclui `hidden = true`).
    pub fn list(&self) -> impl Iterator<Item = &ModelSpec> {
        self.models.iter().filter(|m| !m.hidden)
    }

    /// Inspeciona todos os modelos visíveis para exibição no CLI ou no seletor da GUI.
    #[must_use]
    pub fn inspect_all(&self) -> Vec<ModelListRow> {
        self.list()
            .map(|spec| {
                let (info, error) = match ModelInfo::inspect(&spec.dir) {
                    Ok(info) => (Some(info), None),
                    Err(err) => (None, Some(err.to_string())),
                };
                ModelListRow {
                    spec: spec.clone(),
                    default: self.default.as_deref() == Some(spec.name.as_str()),
                    info,
                    error,
                }
            })
            .collect()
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

    fn available_names(&self) -> String {
        let names: Vec<&str> = self.list().map(|m| m.name.as_str()).collect();
        if names.is_empty() {
            "(nenhum)".to_owned()
        } else {
            names.join(", ")
        }
    }

    /// Resolve o modelo escolhido a partir de [`ModelQuery`].
    ///
    /// # Errors
    ///
    /// Retorna erro se o nome não existir, se o diretório não contiver os arquivos do modelo,
    /// ou se não houver padrão definido com múltiplos modelos disponíveis.
    pub fn resolve(&self, query: &ModelQuery) -> Result<ResolvedModel, ModelRegistryError> {
        // 1. Caminho explícito
        if let Some(dir) = &query.rwkv_dir {
            return Self::from_dir(dir, query.quant);
        }

        // 2. Nome no registro ou diretório existente
        if let Some(name) = &query.model {
            if let Some(spec) = self.get(name) {
                return Self::from_spec(spec, query.quant);
            }
            let as_path = Path::new(name);
            if as_path.join("config.json").is_file() {
                return Self::from_dir(as_path, query.quant);
            }
            return Err(ModelRegistryError::ModelNotFound {
                name: name.clone(),
                available: self.available_names(),
            });
        }

        // 3. Padrão do manifesto
        if let Some(default) = &self.default
            && let Some(spec) = self.get(default)
        {
            return Self::from_spec(spec, query.quant);
        }

        // 4. Modelo único implícito
        let mut visible = self.list();
        if let (Some(only), None) = (visible.next(), visible.next()) {
            return Self::from_spec(only, query.quant);
        }

        Err(ModelRegistryError::NoModelSelected {
            available: self.available_names(),
        })
    }

    fn from_spec(
        spec: &ModelSpec,
        quant_override: Option<QuantChoice>,
    ) -> Result<ResolvedModel, ModelRegistryError> {
        let info = ModelInfo::inspect(&spec.dir)?;
        Ok(ResolvedModel {
            name: spec.name.clone(),
            label: spec.label.clone(),
            dir: spec.dir.clone(),
            quant: quant_override.or(spec.quant),
            chat: spec.chat.clone(),
            info,
        })
    }

    fn from_dir(
        dir: &Path,
        quant_override: Option<QuantChoice>,
    ) -> Result<ResolvedModel, ModelRegistryError> {
        let info = ModelInfo::inspect(dir)?;
        let name = dir.file_name().map_or_else(
            || dir.display().to_string(),
            |n| n.to_string_lossy().into_owned(),
        );
        Ok(ResolvedModel {
            label: name.clone(),
            name,
            dir: dir.to_path_buf(),
            quant: quant_override,
            chat: ModelChatDefaults::default(),
            info,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("ns_core_models_{tag}_{}_{id}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_model(root: &Path, name: &str, isa_ptr_dim: usize) -> PathBuf {
        let dir = root.join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("config.json"),
            format!(
                r#"{{"vocab_size":65536,"d_model":768,"n_layers":12,"head_dim":64,"isa_ptr_dim":{isa_ptr_dim}}}"#
            ),
        )
        .unwrap();
        fs::write(dir.join("model.safetensors"), vec![0_u8; 2048]).unwrap();
        fs::write(dir.join("vocab.bin"), vec![0_u8; 64]).unwrap();
        dir
    }

    fn query(model: Option<&str>) -> ModelQuery {
        ModelQuery {
            model: model.map(str::to_owned),
            ..ModelQuery::default()
        }
    }

    #[test]
    fn manifest_resolves_name_default_chat_defaults_and_relative_dirs() {
        let tmp = TestDir::new("manifest");
        make_model(tmp.path(), "m01", 64);
        make_model(tmp.path(), "m15", 0);
        let manifest = tmp.path().join("models.toml");
        fs::write(
            &manifest,
            r#"
default = "0.1b"
[models."0.1b"]
label = "RWKV-7 0.1B (ISA)"
description = "Agente verificado"
dir = "m01"
quant = "q4_large"
no_think = true
temperature = 0.2

[models."1.5b"]
dir = "m15"
"#,
        )
        .unwrap();

        let reg = ModelRegistry::from_file(&manifest).unwrap();
        assert_eq!(reg.list().count(), 2);

        let by_default = reg.resolve(&query(None)).unwrap();
        assert_eq!(by_default.name, "0.1b");
        assert_eq!(by_default.label, "RWKV-7 0.1B (ISA)");
        assert_eq!(by_default.quant, Some(QuantChoice::Q4Large));
        assert_eq!(by_default.chat.no_think, Some(true));
        assert_eq!(by_default.dir, tmp.path().join("m01"));
        assert!(by_default.info.supports_agent());
        assert_eq!(by_default.info.state_bytes(), 12 * 768 * 66 * 4);

        let by_name = reg.resolve(&query(Some("1.5b"))).unwrap();
        assert_eq!(by_name.quant, None);
        assert_eq!(by_name.info.mode(), "chat");

        let mut override_q = query(Some("0.1b"));
        override_q.quant = Some(QuantChoice::W8);
        assert_eq!(
            reg.resolve(&override_q).unwrap().quant,
            Some(QuantChoice::W8)
        );
    }

    #[test]
    fn rwkv_dir_wins_and_unknown_name_lists_options() {
        let tmp = TestDir::new("explicit");
        let dir = make_model(tmp.path(), "solto", 64);
        let reg = ModelRegistry::default();

        let q = ModelQuery {
            rwkv_dir: Some(dir),
            ..ModelQuery::default()
        };
        assert_eq!(reg.resolve(&q).unwrap().name, "solto");

        let err = reg.resolve(&query(Some("nada"))).unwrap_err();
        assert!(matches!(err, ModelRegistryError::ModelNotFound { .. }));
    }

    #[test]
    fn missing_vocab_file_fails_inspect_and_resolve() {
        let tmp = TestDir::new("missing_vocab");
        let dir = make_model(tmp.path(), "quebrado", 64);
        fs::remove_file(dir.join("vocab.bin")).unwrap();

        let err = ModelInfo::inspect(&dir).unwrap_err();
        assert!(matches!(err, ModelRegistryError::MissingModelFile { .. }));
    }

    #[test]
    fn discovery_finds_models_and_single_model_is_implicit_default() {
        let tmp = TestDir::new("discover");
        make_model(tmp.path(), "rwkv7_a", 64);
        fs::create_dir_all(tmp.path().join("lixo")).unwrap();

        let reg = ModelRegistry::discover(tmp.path());
        assert_eq!(reg.list().count(), 1);
        assert_eq!(reg.resolve(&query(None)).unwrap().name, "rwkv7_a");

        make_model(tmp.path(), "rwkv7_b", 0);
        let reg = ModelRegistry::discover(tmp.path());
        let err = reg.resolve(&query(None)).unwrap_err().to_string();
        assert!(err.contains("rwkv7_a") && err.contains("rwkv7_b"), "{err}");
    }

    #[test]
    fn bad_default_and_inspect_all_rows() {
        let tmp = TestDir::new("rows");
        let manifest = tmp.path().join("models.toml");
        fs::write(&manifest, "default = \"x\"\n[models.y]\ndir = \"y\"\n").unwrap();
        let err = ModelRegistry::from_file(&manifest).unwrap_err();
        assert!(matches!(err, ModelRegistryError::InvalidDefault { .. }));

        make_model(tmp.path(), "isa", 64);
        make_model(tmp.path(), "base", 0);
        let reg = ModelRegistry::discover(tmp.path());
        let rows = reg.inspect_all();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].info.as_ref().unwrap().mode(), "chat");
        assert_eq!(rows[1].info.as_ref().unwrap().mode(), "isa");
    }
}
