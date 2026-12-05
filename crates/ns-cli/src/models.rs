use std::fmt::Write as _;
use std::path::PathBuf;

use anyhow::Result;
use clap::{Args as ClapArgs, ValueEnum};
use ns_core::models::{ModelQuery, ModelRegistry, QuantChoice, ResolvedModel};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliQuantChoice {
    #[value(name = "w8")]
    W8,
    #[value(name = "q4")]
    Q4,
    #[value(name = "q4_large", alias = "q4-large")]
    Q4Large,
    #[value(name = "q4_all", alias = "q4-all")]
    Q4All,
}

impl From<CliQuantChoice> for QuantChoice {
    fn from(value: CliQuantChoice) -> Self {
        match value {
            CliQuantChoice::W8 => Self::W8,
            CliQuantChoice::Q4 => Self::Q4,
            CliQuantChoice::Q4Large => Self::Q4Large,
            CliQuantChoice::Q4All => Self::Q4All,
        }
    }
}

/// Flags de seleção de modelo compartilhadas por `ask` e `chat` (`#[command(flatten)]`).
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
    pub quant: Option<CliQuantChoice>,

    /// Manifesto de modelos (padrão: $NS_MODELS_FILE, ./models.toml, artifacts/models.toml ou ~/.config/neuralsym/models.toml)
    #[arg(long)]
    pub models_file: Option<PathBuf>,
}

impl ModelArgs {
    /// Carrega o registro e resolve o modelo escolhido.
    ///
    /// # Errors
    ///
    /// Propaga erros de leitura do manifesto ou resolução do modelo.
    pub fn resolve(&self) -> Result<ResolvedModel> {
        let registry = ModelRegistry::load(self.models_file.as_deref())?;
        let query = ModelQuery {
            rwkv_dir: self.rwkv_dir.clone(),
            model: self.model.clone(),
            quant: self.quant.map(Into::into),
        };
        Ok(registry.resolve(&query)?)
    }
}

/// Tabela de `models list` para o terminal.
#[must_use]
pub fn render_list(registry: &ModelRegistry) -> String {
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
        "{:<3} {:<18} {:>6} {:>6} {:<5} {:>9} {:>9} {:<12} DIR",
        "", "NOME", "d", "camad.", "modo", "MiB disco", "KiB O(1)", "quant"
    );

    for row in registry.inspect_all() {
        let star = if row.default { "*" } else { "" };
        let quant = row.spec.quant.map_or("env/q4_large", QuantChoice::as_str);

        match row.info {
            Some(i) => {
                let _ = writeln!(
                    out,
                    "{:<3} {:<18} {:>6} {:>6} {:<5} {:>9.1} {:>9.1} {:<12} {}",
                    star,
                    row.spec.name,
                    i.d_model,
                    i.n_layers,
                    i.mode(),
                    i.safetensors_mib(),
                    i.state_kib(),
                    quant,
                    row.spec.dir.display()
                );
            }
            None => {
                let reason = row.error.as_deref().unwrap_or("erro desconhecido");
                let _ = writeln!(
                    out,
                    "{:<3} {:<18} indisponível: {reason} ({})",
                    star,
                    row.spec.name,
                    row.spec.dir.display()
                );
            }
        }
    }

    out
}

/// JSON de `models list --json`.
///
/// # Errors
///
/// Erro de serialização JSON.
pub fn list_json(registry: &ModelRegistry) -> Result<String> {
    Ok(serde_json::to_string_pretty(&registry.inspect_all())?)
}
