
use std::ffi::{c_char, c_void, CString};
use std::sync::OnceLock;
use llmfit_core::hardware::{self, GpuInfo, PcieLink, SystemSpecs};
use llmfit_core::models::{self, AttentionLayout, KvQuant, LlmModel, ModelDatabase, UseCase};
use llmfit_core::fit::{self, CalcConfig, EstimateBasis, FitLevel, InferenceRuntime, ModelFit, RunMode, RunModeFactors, ScoreComponents, ScoringWeights, SortColumn};
use llmfit_core::plan::{self, HardwareEstimate, KvQuantAlternative, PathEstimate, PlanCurrentStatus, PlanEstimate, PlanRequest, UpgradeDelta};
use llmfit_core::storage::{self, ScratchPolicy, StorageEstimate, StorageRequest, StorageSelection};
use llmfit_core::hwprofile::{self, CalibrationEntry, HardwareProfile, LoadedProfile, ProfileCatalog, ProfileHardware, ProfileMatch, ProfileEstimation, ProfileRunModeFactors};
use llmfit_core::analysis::{self, InstalledIndex};
use llmfit_core::concurrency::{self, ConcurrencyEstimate, ConcurrencySlot, InstancePools, InstanceRow, InstancesEstimate};
use llmfit_core::providers::{self, DockerModelRunnerProvider, LlamaCppProvider, LmStudioProvider, MlxProvider, ModelProvider, OllamaProvider, RamaLamaProvider, VllmProvider};

pub(crate) struct JsonHandle(pub String);

pub(crate) fn cs(p: *const c_char) -> String {
    if p.is_null() { return String::new(); }
    unsafe { std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned() }
}
pub(crate) fn ret_str(s: String) -> *const c_char {
    CString::new(s).unwrap_or_else(|_| CString::new("").unwrap()).into_raw()
}
fn ret_json<T: ?Sized + serde::Serialize>(v: &T) -> *const c_char {
    ret_str(serde_json::to_string(v).unwrap_or_else(|_| "{}".to_string()))
}
fn optf(v: Option<f64>) -> f64 { v.unwrap_or(0.0) }
fn opti(v: Option<u64>) -> i64 { v.map(|x| x as i64).unwrap_or(-1) }
fn optu(v: Option<u32>) -> i64 { v.map(|x| x as i64).unwrap_or(-1) }
fn ctx_of(v: i64) -> Option<u32> { if v < 0 { None } else { Some(v as u32) } }
fn parse_ctxs(s: &str) -> Vec<u32> {
    let v: Vec<u32> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
    if v.is_empty() { vec![8192] } else { v }
}
fn parse_quants(s: &str) -> Vec<String> {
    let v: Vec<String> = s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect();
    if v.is_empty() { vec!["Q4_K_M".to_string()] } else { v }
}
fn kv_of(s: &str) -> KvQuant { KvQuant::parse(s).unwrap_or(KvQuant::Fp16) }
fn run_mode_of(i: i64) -> RunMode {
    match i { 0 => RunMode::Gpu, 1 => RunMode::MoeOffload, 2 => RunMode::CpuOffload, 3 => RunMode::CpuOnly, 4 => RunMode::TensorParallel, _ => RunMode::Gpu }
}
fn runtime_of(i: i64) -> InferenceRuntime {
    match i { 0 => InferenceRuntime::LlamaCpp, 1 => InferenceRuntime::Mlx, 2 => InferenceRuntime::Vllm, 3 => InferenceRuntime::BitNet, _ => InferenceRuntime::Unsupported }
}
fn sort_column_of(i: i64) -> SortColumn {
    match i { 0 => SortColumn::Score, 1 => SortColumn::Tps, 2 => SortColumn::Params, 3 => SortColumn::MemPct, 4 => SortColumn::Ctx, 5 => SortColumn::ReleaseDate, 6 => SortColumn::UseCase, 7 => SortColumn::Provider, 8 => SortColumn::QualityFirst, 9 => SortColumn::SpeedFirst, 10 => SortColumn::Headroom, _ => SortColumn::Score }
}
fn use_case_of(i: i64) -> UseCase {
    match i { 0 => UseCase::General, 1 => UseCase::Coding, 2 => UseCase::Reasoning, 3 => UseCase::Chat, 4 => UseCase::Multimodal, 5 => UseCase::Embedding, _ => UseCase::General }
}
fn fit_level_str(f: &FitLevel) -> String {
    match f { FitLevel::Perfect => "Perfect", FitLevel::Good => "Good", FitLevel::Marginal => "Marginal", FitLevel::TooTight => "TooTight" }.to_string()
}
fn run_mode_str(m: &RunMode) -> String { format!("{:?}", m) }
fn runtime_str(r: &InferenceRuntime) -> String { r.label().to_string() }

macro_rules! wrap {
    ($name:ident, $inner:ty) => {
        pub struct $name { pub inner: $inner }
        impl $name { fn new(v: $inner) -> *mut c_void { Box::into_raw(Box::new($name{inner: v})) as *mut c_void } }
    };
}
macro_rules! del {
    ($name:ident, $fun:ident) => {
        #[no_mangle] pub extern "C" fn $fun(handle: *mut c_void) {
            if !handle.is_null() { unsafe { drop(Box::from_raw(handle as *mut $name)); } }
        }
    };
}
macro_rules! acc {
    ($name:ident, $fun:ident, $ret:ty, $body:expr) => {
        #[no_mangle] pub extern "C" fn $fun(handle: *mut c_void) -> $ret {
            if handle.is_null() { return Default::default(); }
            let r = unsafe { &*(handle as *const $name) };
            let v: $ret = $body(r);
            v
        }
    };
}

wrap!(NbSystemSpecs, SystemSpecs);
wrap!(NbGpuInfo, GpuInfo);
wrap!(NbPcieLink, PcieLink);
wrap!(NbModelDatabase, ModelDatabase);
wrap!(NbLlmModel, LlmModel);
wrap!(NbAttentionLayout, AttentionLayout);
wrap!(NbCalcConfig, CalcConfig);
wrap!(NbRunModeFactors, RunModeFactors);
wrap!(NbScoringWeights, ScoringWeights);
wrap!(NbModelFit, ModelFit);
wrap!(NbScoreComponents, ScoreComponents);
wrap!(NbEstimateBasis, EstimateBasis);
wrap!(NbModelFitList, Vec<ModelFit>);
wrap!(NbPlanRequest, PlanRequest);
wrap!(NbPlanEstimate, PlanEstimate);
wrap!(NbHardwareEstimate, HardwareEstimate);
wrap!(NbPathEstimate, PathEstimate);
wrap!(NbUpgradeDelta, UpgradeDelta);
wrap!(NbPlanCurrentStatus, PlanCurrentStatus);
wrap!(NbKvQuantAlternative, KvQuantAlternative);
wrap!(NbStorageRequest, StorageRequest);
wrap!(NbStorageEstimate, StorageEstimate);
wrap!(NbInstalledIndex, InstalledIndex);
wrap!(NbHardwareProfile, HardwareProfile);
wrap!(NbProfileHardware, ProfileHardware);
wrap!(NbProfileMatch, ProfileMatch);
wrap!(NbProfileEstimation, ProfileEstimation);
wrap!(NbProfileRunModeFactors, ProfileRunModeFactors);
wrap!(NbCalibrationEntry, CalibrationEntry);
wrap!(NbLoadedProfile, LoadedProfile);
wrap!(NbProfileCatalog, ProfileCatalog);
wrap!(NbConcurrencyEstimate, ConcurrencyEstimate);
wrap!(NbConcurrencySlot, ConcurrencySlot);
wrap!(NbInstancePools, InstancePools);
wrap!(NbInstancesEstimate, InstancesEstimate);
wrap!(NbInstanceRow, InstanceRow);
wrap!(NbJsonHandle, JsonHandle);

del!(NbSystemSpecs, nb_system_specs_delete);
del!(NbGpuInfo, nb_gpu_info_delete);
del!(NbPcieLink, nb_pcie_link_delete);
del!(NbModelDatabase, nb_model_database_delete);
del!(NbLlmModel, nb_llm_model_delete);
del!(NbAttentionLayout, nb_attention_layout_delete);
del!(NbCalcConfig, nb_calc_config_delete);
del!(NbRunModeFactors, nb_run_mode_factors_delete);
del!(NbScoringWeights, nb_scoring_weights_delete);
del!(NbModelFit, nb_model_fit_delete);
del!(NbScoreComponents, nb_score_components_delete);
del!(NbEstimateBasis, nb_estimate_basis_delete);
del!(NbModelFitList, nb_model_fit_list_delete);
del!(NbPlanRequest, nb_plan_request_delete);
del!(NbPlanEstimate, nb_plan_estimate_delete);
del!(NbHardwareEstimate, nb_hardware_estimate_delete);
del!(NbPathEstimate, nb_path_estimate_delete);
del!(NbUpgradeDelta, nb_upgrade_delta_delete);
del!(NbPlanCurrentStatus, nb_plan_current_status_delete);
del!(NbKvQuantAlternative, nb_kv_quant_alternative_delete);
del!(NbStorageRequest, nb_storage_request_delete);
del!(NbStorageEstimate, nb_storage_estimate_delete);
del!(NbInstalledIndex, nb_installed_index_delete);
del!(NbHardwareProfile, nb_hardware_profile_delete);
del!(NbProfileHardware, nb_profile_hardware_delete);
del!(NbProfileMatch, nb_profile_match_delete);
del!(NbProfileEstimation, nb_profile_estimation_delete);
del!(NbProfileRunModeFactors, nb_profile_run_mode_factors_delete);
del!(NbCalibrationEntry, nb_calibration_entry_delete);
del!(NbLoadedProfile, nb_loaded_profile_delete);
del!(NbProfileCatalog, nb_profile_catalog_delete);
del!(NbConcurrencyEstimate, nb_concurrency_estimate_delete);
del!(NbConcurrencySlot, nb_concurrency_slot_delete);
del!(NbInstancePools, nb_instance_pools_delete);
del!(NbInstancesEstimate, nb_instances_estimate_delete);
del!(NbInstanceRow, nb_instance_row_delete);
del!(NbJsonHandle, nb_json_handle_delete);



fn optu2(v: Option<u32>) -> i64 { v.map(|x| x as i64).unwrap_or(-1) }

pub enum ProviderInner {
    Ollama(OllamaProvider), Mlx(MlxProvider), LlamaCpp(LlamaCppProvider),
    Docker(DockerModelRunnerProvider), LmStudio(LmStudioProvider), Vllm(VllmProvider), RamaLama(RamaLamaProvider),
}
fn prov_new(v: ProviderInner) -> *mut c_void { Box::into_raw(Box::new(v)) as *mut c_void }
fn prov_ref(p: *mut c_void) -> Option<&'static ProviderInner> { if p.is_null() { None } else { Some(unsafe { &*(p as *const ProviderInner) }) } }
fn prov_name(p: *mut c_void) -> String { match prov_ref(p) { Some(ProviderInner::Ollama(x)) => x.name().to_string(), Some(ProviderInner::Mlx(x)) => x.name().to_string(), Some(ProviderInner::LlamaCpp(x)) => x.name().to_string(), Some(ProviderInner::Docker(x)) => x.name().to_string(), Some(ProviderInner::LmStudio(x)) => x.name().to_string(), Some(ProviderInner::Vllm(x)) => x.name().to_string(), Some(ProviderInner::RamaLama(x)) => x.name().to_string(), None => String::new() } }
fn prov_available(p: *mut c_void) -> bool { match prov_ref(p) { Some(ProviderInner::Ollama(x)) => x.is_available(), Some(ProviderInner::Mlx(x)) => x.is_available(), Some(ProviderInner::LlamaCpp(x)) => x.is_available(), Some(ProviderInner::Docker(x)) => x.is_available(), Some(ProviderInner::LmStudio(x)) => x.is_available(), Some(ProviderInner::Vllm(x)) => x.is_available(), Some(ProviderInner::RamaLama(x)) => x.is_available(), None => false } }
fn prov_installed_json(p: *mut c_void) -> String { let v: Vec<String> = match prov_ref(p) { Some(ProviderInner::Ollama(x)) => x.installed_models().into_iter().collect(), Some(ProviderInner::Mlx(x)) => x.installed_models().into_iter().collect(), Some(ProviderInner::LlamaCpp(x)) => x.installed_models().into_iter().collect(), Some(ProviderInner::Docker(x)) => x.installed_models().into_iter().collect(), Some(ProviderInner::LmStudio(x)) => x.installed_models().into_iter().collect(), Some(ProviderInner::Vllm(x)) => x.installed_models().into_iter().collect(), Some(ProviderInner::RamaLama(x)) => x.installed_models().into_iter().collect(), None => Vec::new() }; serde_json::to_string(&v).unwrap_or_else(|_| "[]".to_string()) }
fn counted_json(set: &std::collections::HashSet<String>, count: usize) -> String { let mut v: Vec<String> = set.iter().cloned().collect(); v.sort(); serde_json::json!({"models": v, "count": count}).to_string() }
macro_rules! prov_del_modify { ($fun:ident) => { #[no_mangle] pub extern "C" fn $fun(handle: *mut c_void) { if !handle.is_null() { unsafe { drop(Box::from_raw(handle as *mut ProviderInner)); } } } }; }
prov_del_modify!(nb_provider_base_delete);
prov_del_modify!(nb_ollama_provider_delete);
prov_del_modify!(nb_mlx_provider_delete);
prov_del_modify!(nb_llama_cpp_provider_delete);
prov_del_modify!(nb_lm_studio_provider_delete);
prov_del_modify!(nb_vllm_provider_delete);
prov_del_modify!(nb_rama_lama_provider_delete);
prov_del_modify!(nb_docker_model_runner_provider_delete);
#[no_mangle] pub extern "C" fn nb_ollamaprovider_new() -> *mut c_void { prov_new(ProviderInner::Ollama(OllamaProvider::new())) }
#[no_mangle] pub extern "C" fn nb_mlxprovider_new() -> *mut c_void { prov_new(ProviderInner::Mlx(MlxProvider::new())) }
#[no_mangle] pub extern "C" fn nb_llamacppprovider_new() -> *mut c_void { prov_new(ProviderInner::LlamaCpp(LlamaCppProvider::new())) }
#[no_mangle] pub extern "C" fn nb_llamacppprovider_new_with_dir(path: *const c_char) -> *mut c_void { let mut p = LlamaCppProvider::new(); let s = cs(path); if !s.is_empty() { p.set_models_dir(std::path::PathBuf::from(s)); } prov_new(ProviderInner::LlamaCpp(p)) }
#[no_mangle] pub extern "C" fn nb_lmstudioprovider_new() -> *mut c_void { prov_new(ProviderInner::LmStudio(LmStudioProvider::new())) }
#[no_mangle] pub extern "C" fn nb_vllmprovider_new() -> *mut c_void { prov_new(ProviderInner::Vllm(VllmProvider::new())) }
#[no_mangle] pub extern "C" fn nb_ramalamaprovider_new() -> *mut c_void { prov_new(ProviderInner::RamaLama(RamaLamaProvider::new())) }
#[no_mangle] pub extern "C" fn nb_dockermodelrunnerprovider_new() -> *mut c_void { prov_new(ProviderInner::Docker(DockerModelRunnerProvider::new())) }
macro_rules! prov_trait_fns { ($prefix:ident) => {
    #[no_mangle] pub extern "C" fn $prefix(handle: *mut c_void) -> *const c_char { ret_str(prov_name(handle)) }
}; }

#[no_mangle] pub extern "C" fn nb_ollamaprovider_name(handle: *mut c_void) -> *const c_char { ret_str(prov_name(handle)) }
#[no_mangle] pub extern "C" fn nb_ollamaprovider_is_available(handle: *mut c_void) -> bool { prov_available(handle) }
#[no_mangle] pub extern "C" fn nb_ollamaprovider_installed_models_json(handle: *mut c_void) -> *const c_char { ret_str(prov_installed_json(handle)) }
#[no_mangle] pub extern "C" fn nb_ollamaprovider_start_pull(handle: *mut c_void, modelTag: *const c_char) -> *const c_char { ret_str(serde_json::json!({"error": "pull disabled in transpiled binding", "provider": prov_name(handle), "model_tag": cs(modelTag)}).to_string()) }
#[no_mangle] pub extern "C" fn nb_mlxprovider_name(handle: *mut c_void) -> *const c_char { ret_str(prov_name(handle)) }
#[no_mangle] pub extern "C" fn nb_mlxprovider_is_available(handle: *mut c_void) -> bool { prov_available(handle) }
#[no_mangle] pub extern "C" fn nb_mlxprovider_installed_models_json(handle: *mut c_void) -> *const c_char { ret_str(prov_installed_json(handle)) }
#[no_mangle] pub extern "C" fn nb_mlxprovider_start_pull(handle: *mut c_void, modelTag: *const c_char) -> *const c_char { ret_str(serde_json::json!({"error": "pull disabled in transpiled binding", "provider": prov_name(handle), "model_tag": cs(modelTag)}).to_string()) }
#[no_mangle] pub extern "C" fn nb_llamacppprovider_name(handle: *mut c_void) -> *const c_char { ret_str(prov_name(handle)) }
#[no_mangle] pub extern "C" fn nb_llamacppprovider_is_available(handle: *mut c_void) -> bool { prov_available(handle) }
#[no_mangle] pub extern "C" fn nb_llamacppprovider_installed_models_json(handle: *mut c_void) -> *const c_char { ret_str(prov_installed_json(handle)) }
#[no_mangle] pub extern "C" fn nb_llamacppprovider_start_pull(handle: *mut c_void, modelTag: *const c_char) -> *const c_char { ret_str(serde_json::json!({"error": "pull disabled in transpiled binding", "provider": prov_name(handle), "model_tag": cs(modelTag)}).to_string()) }
#[no_mangle] pub extern "C" fn nb_lmstudioprovider_name(handle: *mut c_void) -> *const c_char { ret_str(prov_name(handle)) }
#[no_mangle] pub extern "C" fn nb_lmstudioprovider_is_available(handle: *mut c_void) -> bool { prov_available(handle) }
#[no_mangle] pub extern "C" fn nb_lmstudioprovider_installed_models_json(handle: *mut c_void) -> *const c_char { ret_str(prov_installed_json(handle)) }
#[no_mangle] pub extern "C" fn nb_lmstudioprovider_start_pull(handle: *mut c_void, modelTag: *const c_char) -> *const c_char { ret_str(serde_json::json!({"error": "pull disabled in transpiled binding", "provider": prov_name(handle), "model_tag": cs(modelTag)}).to_string()) }
#[no_mangle] pub extern "C" fn nb_vllmprovider_name(handle: *mut c_void) -> *const c_char { ret_str(prov_name(handle)) }
#[no_mangle] pub extern "C" fn nb_vllmprovider_is_available(handle: *mut c_void) -> bool { prov_available(handle) }
#[no_mangle] pub extern "C" fn nb_vllmprovider_installed_models_json(handle: *mut c_void) -> *const c_char { ret_str(prov_installed_json(handle)) }
#[no_mangle] pub extern "C" fn nb_vllmprovider_start_pull(handle: *mut c_void, modelTag: *const c_char) -> *const c_char { ret_str(serde_json::json!({"error": "pull disabled in transpiled binding", "provider": prov_name(handle), "model_tag": cs(modelTag)}).to_string()) }
#[no_mangle] pub extern "C" fn nb_ramalamaprovider_name(handle: *mut c_void) -> *const c_char { ret_str(prov_name(handle)) }
#[no_mangle] pub extern "C" fn nb_ramalamaprovider_is_available(handle: *mut c_void) -> bool { prov_available(handle) }
#[no_mangle] pub extern "C" fn nb_ramalamaprovider_installed_models_json(handle: *mut c_void) -> *const c_char { ret_str(prov_installed_json(handle)) }
#[no_mangle] pub extern "C" fn nb_ramalamaprovider_start_pull(handle: *mut c_void, modelTag: *const c_char) -> *const c_char { ret_str(serde_json::json!({"error": "pull disabled in transpiled binding", "provider": prov_name(handle), "model_tag": cs(modelTag)}).to_string()) }
#[no_mangle] pub extern "C" fn nb_dockermodelrunnerprovider_name(handle: *mut c_void) -> *const c_char { ret_str(prov_name(handle)) }
#[no_mangle] pub extern "C" fn nb_dockermodelrunnerprovider_is_available(handle: *mut c_void) -> bool { prov_available(handle) }
#[no_mangle] pub extern "C" fn nb_dockermodelrunnerprovider_installed_models_json(handle: *mut c_void) -> *const c_char { ret_str(prov_installed_json(handle)) }
#[no_mangle] pub extern "C" fn nb_dockermodelrunnerprovider_start_pull(handle: *mut c_void, modelTag: *const c_char) -> *const c_char { ret_str(serde_json::json!({"error": "pull disabled in transpiled binding", "provider": prov_name(handle), "model_tag": cs(modelTag)}).to_string()) }
#[no_mangle] pub extern "C" fn nb_providerbase_name(handle: *mut c_void) -> *const c_char { ret_str(prov_name(handle)) }
#[no_mangle] pub extern "C" fn nb_providerbase_is_available(handle: *mut c_void) -> bool { prov_available(handle) }
#[no_mangle] pub extern "C" fn nb_providerbase_installed_models_json(handle: *mut c_void) -> *const c_char { ret_str(prov_installed_json(handle)) }
#[no_mangle] pub extern "C" fn nb_providerbase_start_pull(handle: *mut c_void, modelTag: *const c_char) -> *const c_char { ret_str(serde_json::json!({"error": "pull disabled in transpiled binding", "provider": prov_name(handle), "model_tag": cs(modelTag)}).to_string()) }
#[no_mangle] pub extern "C" fn nb_system_specs_detect() -> *mut c_void { NbSystemSpecs::new(SystemSpecs::detect()) }
#[no_mangle] pub extern "C" fn nb_system_specs_total_ram_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbSystemSpecs) };r.inner.total_ram_gb }
#[no_mangle] pub extern "C" fn nb_system_specs_available_ram_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbSystemSpecs) };r.inner.available_ram_gb }
#[no_mangle] pub extern "C" fn nb_system_specs_total_cpu_cores(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbSystemSpecs) };r.inner.total_cpu_cores as i64 }
#[no_mangle] pub extern "C" fn nb_system_specs_cpu_name(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbSystemSpecs) };ret_str(r.inner.cpu_name.clone()) }
#[no_mangle] pub extern "C" fn nb_system_specs_has_gpu(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbSystemSpecs) };r.inner.has_gpu }
#[no_mangle] pub extern "C" fn nb_system_specs_gpu_vram_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbSystemSpecs) };optf(r.inner.gpu_vram_gb) }
#[no_mangle] pub extern "C" fn nb_system_specs_total_gpu_vram_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbSystemSpecs) };optf(r.inner.total_gpu_vram_gb) }
#[no_mangle] pub extern "C" fn nb_system_specs_gpu_available_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbSystemSpecs) };optf(r.inner.gpu_available_gb) }
#[no_mangle] pub extern "C" fn nb_system_specs_gpu_name(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbSystemSpecs) };ret_str(r.inner.gpu_name.clone().unwrap_or_default()) }
#[no_mangle] pub extern "C" fn nb_system_specs_gpu_count_info(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbSystemSpecs) };r.inner.gpu_count as i64 }
#[no_mangle] pub extern "C" fn nb_system_specs_gpu_info_count(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbSystemSpecs) };r.inner.gpus.len() as i64 }
#[no_mangle] pub extern "C" fn nb_system_specs_gpu_info_at(handle: *mut c_void, index: i64) -> *mut c_void { let r = unsafe { &*(handle as *const NbSystemSpecs) };match r.inner.gpus.get(index.max(0) as usize) { Some(g) => NbGpuInfo::new(g.clone()), None => std::ptr::null_mut() } }
#[no_mangle] pub extern "C" fn nb_system_specs_is_unified_memory(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbSystemSpecs) };r.inner.unified_memory }
#[no_mangle] pub extern "C" fn nb_system_specs_backend_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbSystemSpecs) };ret_str(r.inner.backend.label().to_string()) }
#[no_mangle] pub extern "C" fn nb_system_specs_is_cluster_mode(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbSystemSpecs) };r.inner.cluster_mode }
#[no_mangle] pub extern "C" fn nb_system_specs_cluster_node_count(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbSystemSpecs) };r.inner.cluster_node_count as i64 }
#[no_mangle] pub extern "C" fn nb_system_specs_gpu_fit_pool_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbSystemSpecs) };r.inner.gpu_fit_pool_gb() }
#[no_mangle] pub extern "C" fn nb_system_specs_cluster_min_gpus_per_node(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbSystemSpecs) };optu(r.inner.cluster_min_gpus_per_node()) }
#[no_mangle] pub extern "C" fn nb_system_specs_narrowed_pcie_warnings_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbSystemSpecs) };ret_json(&r.inner.narrowed_pcie_warnings()) }
#[no_mangle] pub extern "C" fn nb_system_specs_gpu_names_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbSystemSpecs) };ret_json(&r.inner.gpus.iter().map(|g| g.name.clone()).collect::<Vec<_>>()) }
#[no_mangle] pub extern "C" fn nb_system_specs_with_gpu_memory_override(handle: *mut c_void, vramGb: f64) -> *mut c_void { let r = unsafe { &*(handle as *const NbSystemSpecs) };NbSystemSpecs::new(r.inner.clone().with_gpu_memory_override(vramGb)) }
#[no_mangle] pub extern "C" fn nb_system_specs_with_ram_override(handle: *mut c_void, ramGb: f64) -> *mut c_void { let r = unsafe { &*(handle as *const NbSystemSpecs) };NbSystemSpecs::new(r.inner.clone().with_ram_override(ramGb)) }
#[no_mangle] pub extern "C" fn nb_system_specs_with_cpu_core_override(handle: *mut c_void, cores: i64) -> *mut c_void { let r = unsafe { &*(handle as *const NbSystemSpecs) };NbSystemSpecs::new(r.inner.clone().with_cpu_core_override(cores.max(0) as usize)) }
#[no_mangle] pub extern "C" fn nb_system_specs_with_gpu_memory_percent(handle: *mut c_void, percent: f64) -> *mut c_void { let r = unsafe { &*(handle as *const NbSystemSpecs) };NbSystemSpecs::new(r.inner.clone().with_gpu_memory_percent(percent)) }
#[no_mangle] pub extern "C" fn nb_system_specs_with_ram_percent(handle: *mut c_void, percent: f64) -> *mut c_void { let r = unsafe { &*(handle as *const NbSystemSpecs) };NbSystemSpecs::new(r.inner.clone().with_ram_percent(percent)) }
#[no_mangle] pub extern "C" fn nb_system_specs_with_profile_capacity(handle: *mut c_void, totalRamGb: f64, unifiedMemory: bool) -> *mut c_void { let r = unsafe { &*(handle as *const NbSystemSpecs) };NbSystemSpecs::new(r.inner.clone().with_profile_capacity(totalRamGb, unifiedMemory)) }
#[no_mangle] pub extern "C" fn nb_system_specs_with_profile_discrete_gpus(handle: *mut c_void, vramPerCardGb: f64, count: i64, gpuName: *const c_char) -> *mut c_void { let r = unsafe { &*(handle as *const NbSystemSpecs) };{ let n = { let s = cs(gpuName); if s.is_empty() { None } else { Some(s) } }; NbSystemSpecs::new(r.inner.clone().with_profile_discrete_gpus(vramPerCardGb, count.max(1) as u32, n.as_deref())) } }
#[no_mangle] pub extern "C" fn nb_system_specs_with_profile_identity(handle: *mut c_void, cpuName: *const c_char, gpuName: *const c_char) -> *mut c_void { let r = unsafe { &*(handle as *const NbSystemSpecs) };NbSystemSpecs::new(r.inner.clone().with_profile_identity(&cs(cpuName), &cs(gpuName))) }
#[no_mangle] pub extern "C" fn nb_system_specs_clone(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbSystemSpecs) };NbSystemSpecs::new(r.inner.clone()) }
#[no_mangle] pub extern "C" fn nb_system_specs_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbSystemSpecs) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_gpu_info_name(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbGpuInfo) };ret_str(r.inner.name.clone()) }
#[no_mangle] pub extern "C" fn nb_gpu_info_vram_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbGpuInfo) };optf(r.inner.vram_gb) }
#[no_mangle] pub extern "C" fn nb_gpu_info_backend_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbGpuInfo) };ret_str(r.inner.backend.label().to_string()) }
#[no_mangle] pub extern "C" fn nb_gpu_info_count(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbGpuInfo) };r.inner.count as i64 }
#[no_mangle] pub extern "C" fn nb_gpu_info_is_unified_memory(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbGpuInfo) };r.inner.unified_memory }
#[no_mangle] pub extern "C" fn nb_gpu_info_free_vram_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbGpuInfo) };optf(r.inner.free_vram_gb) }
#[no_mangle] pub extern "C" fn nb_gpu_info_pcie_link_count(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbGpuInfo) };r.inner.pcie_links.len() as i64 }
#[no_mangle] pub extern "C" fn nb_gpu_info_pcie_link_at(handle: *mut c_void, index: i64) -> *mut c_void { let r = unsafe { &*(handle as *const NbGpuInfo) };match r.inner.pcie_links.get(index.max(0) as usize) { Some(p) => NbPcieLink::new(*p), None => std::ptr::null_mut() } }
#[no_mangle] pub extern "C" fn nb_gpu_info_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbGpuInfo) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_pcie_link_index(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbPcieLink) };optu(r.inner.index) }
#[no_mangle] pub extern "C" fn nb_pcie_link_generation(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbPcieLink) };r.inner.generation.map(|x| x as i64).unwrap_or(-1) }
#[no_mangle] pub extern "C" fn nb_pcie_link_width(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbPcieLink) };r.inner.width.map(|x| x as i64).unwrap_or(-1) }
#[no_mangle] pub extern "C" fn nb_pcie_link_max_generation(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbPcieLink) };r.inner.max_generation.map(|x| x as i64).unwrap_or(-1) }
#[no_mangle] pub extern "C" fn nb_pcie_link_max_width(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbPcieLink) };r.inner.max_width.map(|x| x as i64).unwrap_or(-1) }
#[no_mangle] pub extern "C" fn nb_pcie_link_is_narrowed(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbPcieLink) };r.inner.is_narrowed() }
#[no_mangle] pub extern "C" fn nb_pcie_link_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbPcieLink) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_model_database_embedded() -> *mut c_void { NbModelDatabase::new(ModelDatabase::embedded()) }
#[no_mangle] pub extern "C" fn nb_model_database_new() -> *mut c_void { NbModelDatabase::new(ModelDatabase::new()) }
#[no_mangle] pub extern "C" fn nb_model_database_get_all_models_count(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbModelDatabase) };r.inner.get_all_models().len() as i64 }
#[no_mangle] pub extern "C" fn nb_model_database_models_json_page(handle: *mut c_void, offset: i64, limit: i64) -> *const c_char { let r = unsafe { &*(handle as *const NbModelDatabase) };{ let all = r.inner.get_all_models(); let off = offset.max(0) as usize; let lim = if limit <= 0 { 100usize } else { limit as usize }; let end = (off + lim).min(all.len()); ret_json(&all[off..end]) } }
#[no_mangle] pub extern "C" fn nb_model_database_find_model_count(handle: *mut c_void, query: *const c_char) -> i64 { let r = unsafe { &*(handle as *const NbModelDatabase) };r.inner.find_model(&cs(query)).len() as i64 }
#[no_mangle] pub extern "C" fn nb_model_database_find_model_json(handle: *mut c_void, query: *const c_char) -> *const c_char { let r = unsafe { &*(handle as *const NbModelDatabase) };{ let v: Vec<LlmModel> = r.inner.find_model(&cs(query)).into_iter().cloned().collect(); ret_json(&v) } }
#[no_mangle] pub extern "C" fn nb_model_database_find_model_at(handle: *mut c_void, query: *const c_char, index: i64) -> *mut c_void { let r = unsafe { &*(handle as *const NbModelDatabase) };{ let v = r.inner.find_model(&cs(query)); match v.get(index.max(0) as usize) { Some(m) => NbLlmModel::new((*m).clone()), None => std::ptr::null_mut() } } }
#[no_mangle] pub extern "C" fn nb_model_database_get_all_model_at(handle: *mut c_void, index: i64) -> *mut c_void { let r = unsafe { &*(handle as *const NbModelDatabase) };match r.inner.get_all_models().get(index.max(0) as usize) { Some(m) => NbLlmModel::new(m.clone()), None => std::ptr::null_mut() } }
#[no_mangle] pub extern "C" fn nb_model_database_models_fitting_system_count(handle: *mut c_void, availableRamGb: f64, hasGpu: bool, vramGb: f64) -> i64 { let r = unsafe { &*(handle as *const NbModelDatabase) };{ let v = if vramGb > 0.0 { Some(vramGb) } else { None }; r.inner.models_fitting_system(availableRamGb, hasGpu, v).len() as i64 } }
#[no_mangle] pub extern "C" fn nb_model_database_info_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbModelDatabase) };ret_str(serde_json::json!({"count": r.inner.get_all_models().len()}).to_string()) }
#[no_mangle] pub extern "C" fn nb_model_database_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbModelDatabase) };ret_str(serde_json::json!({"count": r.inner.get_all_models().len()}).to_string()) }
#[no_mangle] pub extern "C" fn nb_llm_model_name(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbLlmModel) };ret_str(r.inner.name.clone()) }
#[no_mangle] pub extern "C" fn nb_llm_model_provider(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbLlmModel) };ret_str(r.inner.provider.clone()) }
#[no_mangle] pub extern "C" fn nb_llm_model_parameter_count_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbLlmModel) };ret_str(r.inner.parameter_count.clone()) }
#[no_mangle] pub extern "C" fn nb_llm_model_parameters_raw(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbLlmModel) };opti(r.inner.parameters_raw) }
#[no_mangle] pub extern "C" fn nb_llm_model_min_ram_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbLlmModel) };r.inner.min_ram_gb }
#[no_mangle] pub extern "C" fn nb_llm_model_recommended_ram_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbLlmModel) };r.inner.recommended_ram_gb }
#[no_mangle] pub extern "C" fn nb_llm_model_min_vram_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbLlmModel) };optf(r.inner.min_vram_gb) }
#[no_mangle] pub extern "C" fn nb_llm_model_quantization(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbLlmModel) };ret_str(r.inner.quantization.clone()) }
#[no_mangle] pub extern "C" fn nb_llm_model_context_length(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbLlmModel) };r.inner.context_length as i64 }
#[no_mangle] pub extern "C" fn nb_llm_model_use_case_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbLlmModel) };ret_str(r.inner.use_case.clone()) }
#[no_mangle] pub extern "C" fn nb_llm_model_is_moe(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbLlmModel) };r.inner.is_moe }
#[no_mangle] pub extern "C" fn nb_llm_model_num_experts(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbLlmModel) };optu(r.inner.num_experts) }
#[no_mangle] pub extern "C" fn nb_llm_model_active_experts(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbLlmModel) };optu(r.inner.active_experts) }
#[no_mangle] pub extern "C" fn nb_llm_model_active_parameters(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbLlmModel) };opti(r.inner.active_parameters) }
#[no_mangle] pub extern "C" fn nb_llm_model_release_date_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbLlmModel) };ret_str(r.inner.release_date.clone().unwrap_or_default()) }
#[no_mangle] pub extern "C" fn nb_llm_model_format_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbLlmModel) };ret_str(serde_json::to_string(&r.inner.format).unwrap_or_default().trim_matches('"').to_string()) }
#[no_mangle] pub extern "C" fn nb_llm_model_num_attention_heads(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbLlmModel) };optu(r.inner.num_attention_heads) }
#[no_mangle] pub extern "C" fn nb_llm_model_num_key_value_heads(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbLlmModel) };optu(r.inner.num_key_value_heads) }
#[no_mangle] pub extern "C" fn nb_llm_model_num_hidden_layers(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbLlmModel) };optu(r.inner.num_hidden_layers) }
#[no_mangle] pub extern "C" fn nb_llm_model_head_dim(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbLlmModel) };optu(r.inner.head_dim) }
#[no_mangle] pub extern "C" fn nb_llm_model_license_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbLlmModel) };ret_str(r.inner.license.clone().unwrap_or_default()) }
#[no_mangle] pub extern "C" fn nb_llm_model_hidden_size(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbLlmModel) };optu(r.inner.hidden_size) }
#[no_mangle] pub extern "C" fn nb_llm_model_vocab_size(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbLlmModel) };optu(r.inner.vocab_size) }
#[no_mangle] pub extern "C" fn nb_llm_model_architecture_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbLlmModel) };ret_str(r.inner.architecture.clone().unwrap_or_default()) }
#[no_mangle] pub extern "C" fn nb_llm_model_is_mlx_model(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbLlmModel) };r.inner.is_mlx_model() }
#[no_mangle] pub extern "C" fn nb_llm_model_is_prequantized(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbLlmModel) };r.inner.is_prequantized() }
#[no_mangle] pub extern "C" fn nb_llm_model_is_published_precision_safetensors(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbLlmModel) };r.inner.is_published_precision_safetensors() }
#[no_mangle] pub extern "C" fn nb_llm_model_requires_specialized_runtime(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbLlmModel) };r.inner.requires_specialized_runtime() }
#[no_mangle] pub extern "C" fn nb_llm_model_supports_tp(handle: *mut c_void, tpSize: i64) -> bool { let r = unsafe { &*(handle as *const NbLlmModel) };r.inner.supports_tp(tpSize.max(0) as u32) }
#[no_mangle] pub extern "C" fn nb_llm_model_params_b(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbLlmModel) };r.inner.params_b() }
#[no_mangle] pub extern "C" fn nb_llm_model_known_params_b(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbLlmModel) };optf(r.inner.known_params_b()) }
#[no_mangle] pub extern "C" fn nb_llm_model_estimate_disk_gb(handle: *mut c_void, quant: *const c_char) -> f64 { let r = unsafe { &*(handle as *const NbLlmModel) };r.inner.estimate_disk_gb(&cs(quant)) }
#[no_mangle] pub extern "C" fn nb_llm_model_estimate_memory_gb(handle: *mut c_void, quant: *const c_char, ctx: i64) -> f64 { let r = unsafe { &*(handle as *const NbLlmModel) };r.inner.estimate_memory_gb(&cs(quant), ctx.max(0) as u32) }
#[no_mangle] pub extern "C" fn nb_llm_model_estimate_memory_gb_with_kv(handle: *mut c_void, quant: *const c_char, ctx: i64, kv: *const c_char) -> f64 { let r = unsafe { &*(handle as *const NbLlmModel) };r.inner.estimate_memory_gb_with_kv(&cs(quant), ctx.max(0) as u32, kv_of(&cs(kv))) }
#[no_mangle] pub extern "C" fn nb_llm_model_kv_cache_gb(handle: *mut c_void, ctx: i64, kv: *const c_char) -> f64 { let r = unsafe { &*(handle as *const NbLlmModel) };r.inner.kv_cache_gb(ctx.max(0) as u32, kv_of(&cs(kv))) }
#[no_mangle] pub extern "C" fn nb_llm_model_recurrent_state_estimate_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbLlmModel) };r.inner.recurrent_state_estimate_gb() }
#[no_mangle] pub extern "C" fn nb_llm_model_best_quant_for_budget(handle: *mut c_void, budgetGb: f64, ctx: i64) -> *const c_char { let r = unsafe { &*(handle as *const NbLlmModel) };match r.inner.best_quant_for_budget(budgetGb, ctx.max(0) as u32) { Some((q, gb)) => ret_str(format!("{}|{}", q, gb)), None => ret_str(String::new()) } }
#[no_mangle] pub extern "C" fn nb_llm_model_stored_precision_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbLlmModel) };match r.inner.stored_precision() { Some((s, sh)) => ret_str(serde_json::json!({"dtype": s, "share": sh}).to_string()), None => ret_str("null".to_string()) } }
#[no_mangle] pub extern "C" fn nb_llm_model_moe_active_vram_gb_at(handle: *mut c_void, quant: *const c_char) -> f64 { let r = unsafe { &*(handle as *const NbLlmModel) };optf(r.inner.moe_active_vram_gb_at(&cs(quant))) }
#[no_mangle] pub extern "C" fn nb_llm_model_moe_offloaded_ram_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbLlmModel) };optf(r.inner.moe_offloaded_ram_gb()) }
#[no_mangle] pub extern "C" fn nb_llm_model_has_attention_layout(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbLlmModel) };r.inner.effective_attention_layout().is_some() }
#[no_mangle] pub extern "C" fn nb_llm_model_effective_attention_layout(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbLlmModel) };match r.inner.effective_attention_layout() { Some(a) => NbAttentionLayout::new(a), None => std::ptr::null_mut() } }
#[no_mangle] pub extern "C" fn nb_llm_model_clone(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbLlmModel) };NbLlmModel::new(r.inner.clone()) }
#[no_mangle] pub extern "C" fn nb_llm_model_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbLlmModel) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_attention_layout_from_name(name: *const c_char) -> *mut c_void { match models::infer_attention_layout_from_name(&cs(name)) { Some(a) => NbAttentionLayout::new(a), None => std::ptr::null_mut() } }
#[no_mangle] pub extern "C" fn nb_attention_layout_full(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbAttentionLayout) };r.inner.full as i64 }
#[no_mangle] pub extern "C" fn nb_attention_layout_linear(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbAttentionLayout) };r.inner.linear as i64 }
#[no_mangle] pub extern "C" fn nb_attention_layout_total(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbAttentionLayout) };r.inner.total() as i64 }
#[no_mangle] pub extern "C" fn nb_attention_layout_compressible_fraction(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbAttentionLayout) };r.inner.compressible_fraction() }
#[no_mangle] pub extern "C" fn nb_attention_layout_normalized_for_layers(handle: *mut c_void, nLayers: i64) -> *mut c_void { let r = unsafe { &*(handle as *const NbAttentionLayout) };NbAttentionLayout::new(r.inner.normalized_for_layers(nLayers.max(0) as u32)) }
#[no_mangle] pub extern "C" fn nb_attention_layout_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbAttentionLayout) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_calc_config_default() -> *mut c_void { NbCalcConfig::new(CalcConfig::default()) }
#[no_mangle] pub extern "C" fn nb_calc_config_clone(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbCalcConfig) };NbCalcConfig::new(r.inner.clone()) }
#[no_mangle] pub extern "C" fn nb_calc_config_efficiency(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbCalcConfig) };r.inner.efficiency }
#[no_mangle] pub extern "C" fn nb_calc_config_set_efficiency(handle: *mut c_void, value: f64) -> () { { let r = unsafe { &mut *(handle as *mut NbCalcConfig) }; if !handle.is_null() { r.inner.efficiency = value; } } }
#[no_mangle] pub extern "C" fn nb_calc_config_context_cap(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbCalcConfig) };optu(r.inner.context_cap) }
#[no_mangle] pub extern "C" fn nb_calc_config_set_context_cap(handle: *mut c_void, value: i64) -> () { { if !handle.is_null() { let r = unsafe { &mut *(handle as *mut NbCalcConfig) }; r.inner.context_cap = ctx_of(value); } } }
#[no_mangle] pub extern "C" fn nb_calc_config_ddr_bandwidth_gbps(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbCalcConfig) };optf(r.inner.ddr_bandwidth_gbps) }
#[no_mangle] pub extern "C" fn nb_calc_config_set_ddr_bandwidth_gbps(handle: *mut c_void, value: f64) -> () { { if !handle.is_null() { let r = unsafe { &mut *(handle as *mut NbCalcConfig) }; r.inner.ddr_bandwidth_gbps = if value > 0.0 { Some(value) } else { None }; } } }
#[no_mangle] pub extern "C" fn nb_calc_config_gpu_bandwidth_gbps_override(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbCalcConfig) };optf(r.inner.gpu_bandwidth_gbps_override) }
#[no_mangle] pub extern "C" fn nb_calc_config_set_gpu_bandwidth_gbps_override(handle: *mut c_void, value: f64) -> () { { if !handle.is_null() { let r = unsafe { &mut *(handle as *mut NbCalcConfig) }; r.inner.gpu_bandwidth_gbps_override = if value > 0.0 { Some(value) } else { None }; } } }
#[no_mangle] pub extern "C" fn nb_calc_config_gpu_compute_tflops_fp16(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbCalcConfig) };optf(r.inner.gpu_compute_tflops_fp16) }
#[no_mangle] pub extern "C" fn nb_calc_config_set_gpu_compute_tflops_fp16(handle: *mut c_void, value: f64) -> () { { if !handle.is_null() { let r = unsafe { &mut *(handle as *mut NbCalcConfig) }; r.inner.gpu_compute_tflops_fp16 = if value > 0.0 { Some(value) } else { None }; } } }
#[no_mangle] pub extern "C" fn nb_calc_config_run_mode_factor(handle: *mut c_void, runMode: i64) -> f64 { let r = unsafe { &*(handle as *const NbCalcConfig) };r.inner.run_mode_factors.for_run_mode(run_mode_of(runMode)) }
#[no_mangle] pub extern "C" fn nb_calc_config_scoring_weight(handle: *mut c_void, useCase: i64, component: i64) -> f64 { let r = unsafe { &*(handle as *const NbCalcConfig) };{ let w = r.inner.scoring_weights.get(use_case_of(useCase)); match component { 0 => w.0, 1 => w.1, 2 => w.2, _ => w.3 } } }
#[no_mangle] pub extern "C" fn nb_calc_config_run_mode_factors(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbCalcConfig) };NbRunModeFactors::new(r.inner.run_mode_factors) }
#[no_mangle] pub extern "C" fn nb_calc_config_with_context_cap(handle: *mut c_void, value: i64) -> *mut c_void { let r = unsafe { &*(handle as *const NbCalcConfig) };{ let mut c = r.inner.clone(); c.context_cap = ctx_of(value); NbCalcConfig::new(c) } }
#[no_mangle] pub extern "C" fn nb_calc_config_with_efficiency(handle: *mut c_void, value: f64) -> *mut c_void { let r = unsafe { &*(handle as *const NbCalcConfig) };{ let mut c = r.inner.clone(); c.efficiency = value; NbCalcConfig::new(c) } }
#[no_mangle] pub extern "C" fn nb_calc_config_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbCalcConfig) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_run_mode_factors_default() -> *mut c_void { NbRunModeFactors::new(RunModeFactors::default()) }
#[no_mangle] pub extern "C" fn nb_run_mode_factors_gpu(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbRunModeFactors) };r.inner.gpu }
#[no_mangle] pub extern "C" fn nb_run_mode_factors_tensor_parallel(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbRunModeFactors) };r.inner.tensor_parallel }
#[no_mangle] pub extern "C" fn nb_run_mode_factors_moe_offload(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbRunModeFactors) };r.inner.moe_offload }
#[no_mangle] pub extern "C" fn nb_run_mode_factors_cpu_offload(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbRunModeFactors) };r.inner.cpu_offload }
#[no_mangle] pub extern "C" fn nb_run_mode_factors_cpu_only(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbRunModeFactors) };r.inner.cpu_only }
#[no_mangle] pub extern "C" fn nb_run_mode_factors_for_run_mode(handle: *mut c_void, runMode: i64) -> f64 { let r = unsafe { &*(handle as *const NbRunModeFactors) };r.inner.for_run_mode(run_mode_of(runMode)) }
#[no_mangle] pub extern "C" fn nb_run_mode_factors_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbRunModeFactors) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_scoring_weights_default() -> *mut c_void { NbScoringWeights::new(ScoringWeights::default()) }
#[no_mangle] pub extern "C" fn nb_scoring_weights_weight_at(handle: *mut c_void, useCase: i64, component: i64) -> f64 { let r = unsafe { &*(handle as *const NbScoringWeights) };{ let w = r.inner.get(use_case_of(useCase)); match component { 0 => w.0, 1 => w.1, 2 => w.2, _ => w.3 } } }
#[no_mangle] pub extern "C" fn nb_scoring_weights_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbScoringWeights) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_model_fit_analyze(model: *mut c_void, specs: *mut c_void) -> *mut c_void { { if model.is_null() || specs.is_null() { return std::ptr::null_mut(); } let m = unsafe { &*(model as *const NbLlmModel) }; let s = unsafe { &*(specs as *const NbSystemSpecs) }; NbModelFit::new(ModelFit::analyze(&m.inner, &s.inner)) } }
#[no_mangle] pub extern "C" fn nb_model_fit_analyze_with_context_limit(model: *mut c_void, specs: *mut c_void, ctx: i64) -> *mut c_void { { if model.is_null() || specs.is_null() { return std::ptr::null_mut(); } let m = unsafe { &*(model as *const NbLlmModel) }; let s = unsafe { &*(specs as *const NbSystemSpecs) }; NbModelFit::new(ModelFit::analyze_with_context_limit(&m.inner, &s.inner, ctx_of(ctx))) } }
#[no_mangle] pub extern "C" fn nb_model_fit_clone(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbModelFit) };NbModelFit::new(r.inner.clone()) }
#[no_mangle] pub extern "C" fn nb_model_fit_model_name(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbModelFit) };ret_str(r.inner.model.name.clone()) }
#[no_mangle] pub extern "C" fn nb_model_fit_model_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbModelFit) };ret_json(&r.inner.model) }
#[no_mangle] pub extern "C" fn nb_model_fit_fit_level_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbModelFit) };ret_str(fit_level_str(&r.inner.fit_level)) }
#[no_mangle] pub extern "C" fn nb_model_fit_run_mode_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbModelFit) };ret_str(run_mode_str(&r.inner.run_mode)) }
#[no_mangle] pub extern "C" fn nb_model_fit_memory_required_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbModelFit) };r.inner.memory_required_gb }
#[no_mangle] pub extern "C" fn nb_model_fit_memory_available_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbModelFit) };r.inner.memory_available_gb }
#[no_mangle] pub extern "C" fn nb_model_fit_utilization_pct(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbModelFit) };r.inner.utilization_pct }
#[no_mangle] pub extern "C" fn nb_model_fit_score(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbModelFit) };r.inner.score }
#[no_mangle] pub extern "C" fn nb_model_fit_estimated_tps(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbModelFit) };r.inner.estimated_tps }
#[no_mangle] pub extern "C" fn nb_model_fit_best_quant(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbModelFit) };ret_str(r.inner.best_quant.clone()) }
#[no_mangle] pub extern "C" fn nb_model_fit_use_case_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbModelFit) };ret_str(format!("{:?}", r.inner.use_case)) }
#[no_mangle] pub extern "C" fn nb_model_fit_runtime_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbModelFit) };ret_str(runtime_str(&r.inner.runtime)) }
#[no_mangle] pub extern "C" fn nb_model_fit_is_installed(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbModelFit) };r.inner.installed }
#[no_mangle] pub extern "C" fn nb_model_fit_fits_with_turboquant(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbModelFit) };r.inner.fits_with_turboquant }
#[no_mangle] pub extern "C" fn nb_model_fit_effective_context_length(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbModelFit) };r.inner.effective_context_length as i64 }
#[no_mangle] pub extern "C" fn nb_model_fit_usable_context(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbModelFit) };r.inner.usable_context as i64 }
#[no_mangle] pub extern "C" fn nb_model_fit_tp_size(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbModelFit) };optu(r.inner.tp_size) }
#[no_mangle] pub extern "C" fn nb_model_fit_pp_size(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbModelFit) };optu(r.inner.pp_size) }
#[no_mangle] pub extern "C" fn nb_model_fit_estimate_confidence_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbModelFit) };ret_str(r.inner.effective_estimate_confidence().code().to_string()) }
#[no_mangle] pub extern "C" fn nb_model_fit_score_quality(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbModelFit) };r.inner.score_components.quality }
#[no_mangle] pub extern "C" fn nb_model_fit_score_speed(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbModelFit) };r.inner.score_components.speed }
#[no_mangle] pub extern "C" fn nb_model_fit_score_fit(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbModelFit) };r.inner.score_components.fit }
#[no_mangle] pub extern "C" fn nb_model_fit_score_context(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbModelFit) };r.inner.score_components.context }
#[no_mangle] pub extern "C" fn nb_model_fit_score_components(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbModelFit) };NbScoreComponents::new(r.inner.score_components) }
#[no_mangle] pub extern "C" fn nb_model_fit_estimate_basis(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbModelFit) };NbEstimateBasis::new(r.inner.estimate_basis.clone()) }
#[no_mangle] pub extern "C" fn nb_model_fit_notes_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbModelFit) };ret_json(&r.inner.notes) }
#[no_mangle] pub extern "C" fn nb_model_fit_fit_text(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbModelFit) };ret_str(r.inner.fit_text().to_string()) }
#[no_mangle] pub extern "C" fn nb_model_fit_fit_emoji(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbModelFit) };ret_str(r.inner.fit_emoji().to_string()) }
#[no_mangle] pub extern "C" fn nb_model_fit_runtime_text(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbModelFit) };ret_str(r.inner.runtime_text().to_string()) }
#[no_mangle] pub extern "C" fn nb_model_fit_run_mode_text(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbModelFit) };ret_str(r.inner.run_mode_text().to_string()) }
#[no_mangle] pub extern "C" fn nb_model_fit_context_display(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbModelFit) };ret_str(r.inner.context_display()) }
#[no_mangle] pub extern "C" fn nb_model_fit_context_severely_limited(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbModelFit) };r.inner.context_severely_limited() }
#[no_mangle] pub extern "C" fn nb_model_fit_reports_speed(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbModelFit) };r.inner.reports_speed() }
#[no_mangle] pub extern "C" fn nb_model_fit_estimate_memory_at_context(handle: *mut c_void, specs: *mut c_void, quant: *const c_char, ctx: i64) -> f64 { { if handle.is_null() || specs.is_null() { return 0.0; } let r = unsafe { &*(handle as *const NbModelFit) }; let s = unsafe { &*(specs as *const NbSystemSpecs) }; r.inner.estimate_memory_gb_at_context(&s.inner, &cs(quant), ctx.max(0) as u32) } }
#[no_mangle] pub extern "C" fn nb_model_fit_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbModelFit) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_score_components_zero() -> *mut c_void { NbScoreComponents::new(ScoreComponents{quality:0.0,speed:0.0,fit:0.0,context:0.0}) }
#[no_mangle] pub extern "C" fn nb_score_components_quality(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbScoreComponents) };r.inner.quality }
#[no_mangle] pub extern "C" fn nb_score_components_speed(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbScoreComponents) };r.inner.speed }
#[no_mangle] pub extern "C" fn nb_score_components_fit(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbScoreComponents) };r.inner.fit }
#[no_mangle] pub extern "C" fn nb_score_components_context(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbScoreComponents) };r.inner.context }
#[no_mangle] pub extern "C" fn nb_score_components_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbScoreComponents) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_estimate_basis_method(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbEstimateBasis) };ret_str(r.inner.method.clone()) }
#[no_mangle] pub extern "C" fn nb_estimate_basis_gpu_bandwidth_gbps(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbEstimateBasis) };optf(r.inner.gpu_bandwidth_gbps) }
#[no_mangle] pub extern "C" fn nb_estimate_basis_ddr_bandwidth_gbps(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbEstimateBasis) };optf(r.inner.ddr_bandwidth_gbps) }
#[no_mangle] pub extern "C" fn nb_estimate_basis_efficiency(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbEstimateBasis) };r.inner.efficiency }
#[no_mangle] pub extern "C" fn nb_estimate_basis_assumed_context(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbEstimateBasis) };r.inner.assumed_context as i64 }
#[no_mangle] pub extern "C" fn nb_estimate_basis_local_calibration(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbEstimateBasis) };optf(r.inner.local_calibration) }
#[no_mangle] pub extern "C" fn nb_estimate_basis_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbEstimateBasis) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_model_fit_list_build(db: *mut c_void, specs: *mut c_void, installed: *mut c_void, ctx: i64) -> *mut c_void { { if db.is_null() || specs.is_null() || installed.is_null() { return std::ptr::null_mut(); } let d = unsafe { &*(db as *const NbModelDatabase) }; let s = unsafe { &*(specs as *const NbSystemSpecs) }; let i = unsafe { &*(installed as *const NbInstalledIndex) }; NbModelFitList::new(llmfit_core::analysis::build_model_fits(&d.inner, &s.inner, &i.inner, ctx_of(ctx), None)) } }
#[no_mangle] pub extern "C" fn nb_model_fit_list_build_with_config(db: *mut c_void, specs: *mut c_void, installed: *mut c_void, ctx: i64, config: *mut c_void) -> *mut c_void { { if db.is_null() || specs.is_null() || installed.is_null() || config.is_null() { return std::ptr::null_mut(); } let d = unsafe { &*(db as *const NbModelDatabase) }; let s = unsafe { &*(specs as *const NbSystemSpecs) }; let i = unsafe { &*(installed as *const NbInstalledIndex) }; let c = unsafe { &*(config as *const NbCalcConfig) }; NbModelFitList::new(llmfit_core::analysis::build_model_fits_with_config(&d.inner, &s.inner, &i.inner, ctx_of(ctx), c.inner.clone())) } }
#[no_mangle] pub extern "C" fn nb_model_fit_list_len(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbModelFitList) };r.inner.len() as i64 }
#[no_mangle] pub extern "C" fn nb_model_fit_list_fit_at(handle: *mut c_void, index: i64) -> *mut c_void { let r = unsafe { &*(handle as *const NbModelFitList) };match r.inner.get(index.max(0) as usize) { Some(f) => NbModelFit::new(f.clone()), None => std::ptr::null_mut() } }
#[no_mangle] pub extern "C" fn nb_model_fit_list_fit_name_at(handle: *mut c_void, index: i64) -> *const c_char { let r = unsafe { &*(handle as *const NbModelFitList) };match r.inner.get(index.max(0) as usize) { Some(f) => ret_str(f.model.name.clone()), None => ret_str(String::new()) } }
#[no_mangle] pub extern "C" fn nb_model_fit_list_fit_score_at(handle: *mut c_void, index: i64) -> f64 { let r = unsafe { &*(handle as *const NbModelFitList) };r.inner.get(index.max(0) as usize).map(|f| f.score).unwrap_or(0.0) }
#[no_mangle] pub extern "C" fn nb_model_fit_list_fit_tps_at(handle: *mut c_void, index: i64) -> f64 { let r = unsafe { &*(handle as *const NbModelFitList) };r.inner.get(index.max(0) as usize).map(|f| f.estimated_tps).unwrap_or(0.0) }
#[no_mangle] pub extern "C" fn nb_model_fit_list_fit_level_at(handle: *mut c_void, index: i64) -> *const c_char { let r = unsafe { &*(handle as *const NbModelFitList) };match r.inner.get(index.max(0) as usize) { Some(f) => ret_str(fit_level_str(&f.fit_level)), None => ret_str(String::new()) } }
#[no_mangle] pub extern "C" fn nb_model_fit_list_count_fitting(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbModelFitList) };r.inner.iter().filter(|f| f.fit_level != FitLevel::TooTight).count() as i64 }
#[no_mangle] pub extern "C" fn nb_model_fit_list_rank_json(handle: *mut c_void, sortColumn: i64, installedFirst: bool, ascending: bool) -> *const c_char { let r = unsafe { &*(handle as *const NbModelFitList) };{ let ranked = fit::rank_models_by_fit_opts_col_dir(r.inner.clone(), installedFirst, sort_column_of(sortColumn), ascending); let top: Vec<&ModelFit> = ranked.iter().take(100).collect(); ret_json(&top) } }
#[no_mangle] pub extern "C" fn nb_model_fit_list_fits_json_page(handle: *mut c_void, offset: i64, limit: i64) -> *const c_char { let r = unsafe { &*(handle as *const NbModelFitList) };{ let off = offset.max(0) as usize; let lim = if limit <= 0 { 50usize } else { limit as usize }; let end = (off + lim).min(r.inner.len()); if off > end { ret_str("[]".to_string()) } else { ret_json(&r.inner[off..end]) } } }
#[no_mangle] pub extern "C" fn nb_model_fit_list_estimate_storage(handle: *mut c_void, keep: i64, selection: *const c_char, osReserveGb: f64, scratchFixedGb: f64, headroom: i64, perfect: bool) -> *mut c_void { let r = unsafe { &*(handle as *const NbModelFitList) };{ let req = StorageRequest { keep: keep.max(1) as usize, selection: if cs(selection).to_lowercase().contains("larg") { StorageSelection::Largest } else { StorageSelection::Score }, os_reserve_gb: osReserveGb, scratch: if scratchFixedGb > 0.0 { ScratchPolicy::Fixed(scratchFixedGb) } else { ScratchPolicy::Auto }, headroom_percent: headroom.clamp(0, 99) as u8, perfect }; match storage::estimate_storage(r.inner.clone(), &req) { Ok(e) => NbStorageEstimate::new(e), Err(_) => std::ptr::null_mut() } } }
#[no_mangle] pub extern "C" fn nb_model_fit_list_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbModelFitList) };ret_str(serde_json::json!({"count": r.inner.len()}).to_string()) }
#[no_mangle] pub extern "C" fn nb_plan_request_create(ctx: i64, quant: *const c_char, targetTps: f64, kv: *const c_char) -> *mut c_void { { let q = cs(quant); let kv = cs(kv); NbPlanRequest::new(PlanRequest{ context: ctx.max(0) as u32, quant: if q.is_empty() { None } else { Some(q) }, target_tps: if targetTps > 0.0 { Some(targetTps) } else { None }, kv_quant: if kv.is_empty() { None } else { Some(kv_of(&kv)) } }) } }
#[no_mangle] pub extern "C" fn nb_plan_request_default() -> *mut c_void { NbPlanRequest::new(PlanRequest{ context: 8192, quant: None, target_tps: None, kv_quant: None }) }
#[no_mangle] pub extern "C" fn nb_plan_request_clone(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbPlanRequest) };NbPlanRequest::new(r.inner.clone()) }
#[no_mangle] pub extern "C" fn nb_plan_request_context(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbPlanRequest) };r.inner.context as i64 }
#[no_mangle] pub extern "C" fn nb_plan_request_quant_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbPlanRequest) };ret_str(r.inner.quant.clone().unwrap_or_default()) }
#[no_mangle] pub extern "C" fn nb_plan_request_target_tps(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbPlanRequest) };optf(r.inner.target_tps) }
#[no_mangle] pub extern "C" fn nb_plan_request_kv_quant_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbPlanRequest) };ret_str(r.inner.kv_quant.as_ref().map(|k| k.label().to_string()).unwrap_or_default()) }
#[no_mangle] pub extern "C" fn nb_plan_request_with_context(handle: *mut c_void, ctx: i64) -> *mut c_void { let r = unsafe { &*(handle as *const NbPlanRequest) };{ let mut v = r.inner.clone(); v.context = ctx.max(0) as u32; NbPlanRequest::new(v) } }
#[no_mangle] pub extern "C" fn nb_plan_request_with_quant(handle: *mut c_void, quant: *const c_char) -> *mut c_void { let r = unsafe { &*(handle as *const NbPlanRequest) };{ let mut v = r.inner.clone(); let q = cs(quant); v.quant = if q.is_empty() { None } else { Some(q) }; NbPlanRequest::new(v) } }
#[no_mangle] pub extern "C" fn nb_plan_request_with_target_tps(handle: *mut c_void, tps: f64) -> *mut c_void { let r = unsafe { &*(handle as *const NbPlanRequest) };{ let mut v = r.inner.clone(); v.target_tps = if tps > 0.0 { Some(tps) } else { None }; NbPlanRequest::new(v) } }
#[no_mangle] pub extern "C" fn nb_plan_request_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbPlanRequest) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_plan_estimate_estimate(model: *mut c_void, request: *mut c_void, specs: *mut c_void) -> *mut c_void { { if model.is_null() || request.is_null() || specs.is_null() { return std::ptr::null_mut(); } let m = unsafe { &*(model as *const NbLlmModel) }; let q = unsafe { &*(request as *const NbPlanRequest) }; let s = unsafe { &*(specs as *const NbSystemSpecs) }; match plan::estimate_model_plan(&m.inner, &q.inner, &s.inner) { Ok(e) => NbPlanEstimate::new(e), Err(_) => std::ptr::null_mut() } } }
#[no_mangle] pub extern "C" fn nb_plan_estimate_estimate_with_config(model: *mut c_void, request: *mut c_void, specs: *mut c_void, config: *mut c_void) -> *mut c_void { { if model.is_null() || request.is_null() || specs.is_null() || config.is_null() { return std::ptr::null_mut(); } let m = unsafe { &*(model as *const NbLlmModel) }; let q = unsafe { &*(request as *const NbPlanRequest) }; let s = unsafe { &*(specs as *const NbSystemSpecs) }; let c = unsafe { &*(config as *const NbCalcConfig) }; match plan::estimate_model_plan_with_config(&m.inner, &q.inner, &s.inner, &c.inner) { Ok(e) => NbPlanEstimate::new(e), Err(_) => std::ptr::null_mut() } } }
#[no_mangle] pub extern "C" fn nb_plan_estimate_clone(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbPlanEstimate) };NbPlanEstimate::new(r.inner.clone()) }
#[no_mangle] pub extern "C" fn nb_plan_estimate_model_name(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbPlanEstimate) };ret_str(r.inner.model_name.clone()) }
#[no_mangle] pub extern "C" fn nb_plan_estimate_provider(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbPlanEstimate) };ret_str(r.inner.provider.clone()) }
#[no_mangle] pub extern "C" fn nb_plan_estimate_quantization(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbPlanEstimate) };ret_str(r.inner.quantization.clone()) }
#[no_mangle] pub extern "C" fn nb_plan_estimate_context(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbPlanEstimate) };r.inner.context as i64 }
#[no_mangle] pub extern "C" fn nb_plan_estimate_disk_size_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbPlanEstimate) };r.inner.disk_size_gb }
#[no_mangle] pub extern "C" fn nb_plan_estimate_kv_quant_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbPlanEstimate) };ret_str(r.inner.kv_quant.label().to_string()) }
#[no_mangle] pub extern "C" fn nb_plan_estimate_target_tps(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbPlanEstimate) };optf(r.inner.target_tps) }
#[no_mangle] pub extern "C" fn nb_plan_estimate_estimate_notice(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbPlanEstimate) };ret_str(r.inner.estimate_notice.clone()) }
#[no_mangle] pub extern "C" fn nb_plan_estimate_minimum(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbPlanEstimate) };NbHardwareEstimate::new(r.inner.minimum.clone()) }
#[no_mangle] pub extern "C" fn nb_plan_estimate_recommended(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbPlanEstimate) };NbHardwareEstimate::new(r.inner.recommended.clone()) }
#[no_mangle] pub extern "C" fn nb_plan_estimate_current(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbPlanEstimate) };NbPlanCurrentStatus::new(r.inner.current.clone()) }
#[no_mangle] pub extern "C" fn nb_plan_estimate_run_path_count(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbPlanEstimate) };r.inner.run_paths.len() as i64 }
#[no_mangle] pub extern "C" fn nb_plan_estimate_run_path_at(handle: *mut c_void, index: i64) -> *mut c_void { let r = unsafe { &*(handle as *const NbPlanEstimate) };match r.inner.run_paths.get(index.max(0) as usize) { Some(p) => NbPathEstimate::new(p.clone()), None => std::ptr::null_mut() } }
#[no_mangle] pub extern "C" fn nb_plan_estimate_upgrade_delta_count(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbPlanEstimate) };r.inner.upgrade_deltas.len() as i64 }
#[no_mangle] pub extern "C" fn nb_plan_estimate_upgrade_delta_at(handle: *mut c_void, index: i64) -> *mut c_void { let r = unsafe { &*(handle as *const NbPlanEstimate) };match r.inner.upgrade_deltas.get(index.max(0) as usize) { Some(p) => NbUpgradeDelta::new(p.clone()), None => std::ptr::null_mut() } }
#[no_mangle] pub extern "C" fn nb_plan_estimate_kv_alternative_count(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbPlanEstimate) };r.inner.kv_alternatives.len() as i64 }
#[no_mangle] pub extern "C" fn nb_plan_estimate_kv_alternative_at(handle: *mut c_void, index: i64) -> *mut c_void { let r = unsafe { &*(handle as *const NbPlanEstimate) };match r.inner.kv_alternatives.get(index.max(0) as usize) { Some(p) => NbKvQuantAlternative::new(p.clone()), None => std::ptr::null_mut() } }
#[no_mangle] pub extern "C" fn nb_plan_estimate_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbPlanEstimate) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_hardware_estimate_create(vramGb: f64, ramGb: f64, cores: i64) -> *mut c_void { NbHardwareEstimate::new(HardwareEstimate{ vram_gb: if vramGb > 0.0 { Some(vramGb) } else { None }, ram_gb: ramGb, cpu_cores: cores.max(0) as usize }) }
#[no_mangle] pub extern "C" fn nb_hardware_estimate_clone(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbHardwareEstimate) };NbHardwareEstimate::new(r.inner.clone()) }
#[no_mangle] pub extern "C" fn nb_hardware_estimate_vram_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbHardwareEstimate) };optf(r.inner.vram_gb) }
#[no_mangle] pub extern "C" fn nb_hardware_estimate_ram_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbHardwareEstimate) };r.inner.ram_gb }
#[no_mangle] pub extern "C" fn nb_hardware_estimate_cpu_cores(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbHardwareEstimate) };r.inner.cpu_cores as i64 }
#[no_mangle] pub extern "C" fn nb_hardware_estimate_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbHardwareEstimate) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_path_estimate_clone(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbPathEstimate) };NbPathEstimate::new(r.inner.clone()) }
#[no_mangle] pub extern "C" fn nb_path_estimate_path_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbPathEstimate) };ret_str(r.inner.path.label().to_string()) }
#[no_mangle] pub extern "C" fn nb_path_estimate_is_feasible(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbPathEstimate) };r.inner.feasible }
#[no_mangle] pub extern "C" fn nb_path_estimate_estimated_tps(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbPathEstimate) };optf(r.inner.estimated_tps) }
#[no_mangle] pub extern "C" fn nb_path_estimate_fit_level_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbPathEstimate) };ret_str(r.inner.fit_level.as_ref().map(|f| fit_level_str(f)).unwrap_or_default()) }
#[no_mangle] pub extern "C" fn nb_path_estimate_notes_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbPathEstimate) };ret_json(&r.inner.notes) }
#[no_mangle] pub extern "C" fn nb_path_estimate_minimum(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbPathEstimate) };match &r.inner.minimum { Some(m) => NbHardwareEstimate::new(m.clone()), None => std::ptr::null_mut() } }
#[no_mangle] pub extern "C" fn nb_path_estimate_recommended(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbPathEstimate) };match &r.inner.recommended { Some(m) => NbHardwareEstimate::new(m.clone()), None => std::ptr::null_mut() } }
#[no_mangle] pub extern "C" fn nb_path_estimate_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbPathEstimate) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_upgrade_delta_clone(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbUpgradeDelta) };NbUpgradeDelta::new(r.inner.clone()) }
#[no_mangle] pub extern "C" fn nb_upgrade_delta_resource(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbUpgradeDelta) };ret_str(r.inner.resource.clone()) }
#[no_mangle] pub extern "C" fn nb_upgrade_delta_add_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbUpgradeDelta) };optf(r.inner.add_gb) }
#[no_mangle] pub extern "C" fn nb_upgrade_delta_add_cores(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbUpgradeDelta) };r.inner.add_cores.map(|x| x as i64).unwrap_or(-1) }
#[no_mangle] pub extern "C" fn nb_upgrade_delta_target_fit_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbUpgradeDelta) };ret_str(r.inner.target_fit.as_ref().map(|f| fit_level_str(f)).unwrap_or_default()) }
#[no_mangle] pub extern "C" fn nb_upgrade_delta_path_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbUpgradeDelta) };ret_str(r.inner.path.label().to_string()) }
#[no_mangle] pub extern "C" fn nb_upgrade_delta_description(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbUpgradeDelta) };ret_str(r.inner.description.clone()) }
#[no_mangle] pub extern "C" fn nb_upgrade_delta_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbUpgradeDelta) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_plan_current_status_clone(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbPlanCurrentStatus) };NbPlanCurrentStatus::new(r.inner.clone()) }
#[no_mangle] pub extern "C" fn nb_plan_current_status_fit_level_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbPlanCurrentStatus) };ret_str(fit_level_str(&r.inner.fit_level)) }
#[no_mangle] pub extern "C" fn nb_plan_current_status_run_mode_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbPlanCurrentStatus) };ret_str(run_mode_str(&r.inner.run_mode)) }
#[no_mangle] pub extern "C" fn nb_plan_current_status_estimated_tps(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbPlanCurrentStatus) };r.inner.estimated_tps }
#[no_mangle] pub extern "C" fn nb_plan_current_status_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbPlanCurrentStatus) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_kv_quant_alternative_clone(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbKvQuantAlternative) };NbKvQuantAlternative::new(r.inner.clone()) }
#[no_mangle] pub extern "C" fn nb_kv_quant_alternative_kv_quant_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbKvQuantAlternative) };ret_str(r.inner.kv_quant.label().to_string()) }
#[no_mangle] pub extern "C" fn nb_kv_quant_alternative_memory_required_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbKvQuantAlternative) };r.inner.memory_required_gb }
#[no_mangle] pub extern "C" fn nb_kv_quant_alternative_kv_cache_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbKvQuantAlternative) };r.inner.kv_cache_gb }
#[no_mangle] pub extern "C" fn nb_kv_quant_alternative_savings_fraction(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbKvQuantAlternative) };r.inner.savings_fraction }
#[no_mangle] pub extern "C" fn nb_kv_quant_alternative_note_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbKvQuantAlternative) };ret_str(r.inner.note.clone().unwrap_or_default()) }
#[no_mangle] pub extern "C" fn nb_kv_quant_alternative_is_supported(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbKvQuantAlternative) };r.inner.supported }
#[no_mangle] pub extern "C" fn nb_kv_quant_alternative_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbKvQuantAlternative) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_storage_request_create(keep: i64, selection: *const c_char, osReserveGb: f64, scratchFixedGb: f64, headroom: i64, perfect: bool) -> *mut c_void { { let sel = if cs(selection).to_lowercase().contains("larg") { StorageSelection::Largest } else { StorageSelection::Score }; NbStorageRequest::new(StorageRequest{ keep: keep.max(0) as usize, selection: sel, os_reserve_gb: osReserveGb, scratch: if scratchFixedGb > 0.0 { ScratchPolicy::Fixed(scratchFixedGb) } else { ScratchPolicy::Auto }, headroom_percent: headroom.clamp(0,99) as u8, perfect }) } }
#[no_mangle] pub extern "C" fn nb_storage_request_default() -> *mut c_void { NbStorageRequest::new(StorageRequest::default()) }
#[no_mangle] pub extern "C" fn nb_storage_request_clone(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbStorageRequest) };NbStorageRequest::new(r.inner.clone()) }
#[no_mangle] pub extern "C" fn nb_storage_request_keep(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbStorageRequest) };r.inner.keep as i64 }
#[no_mangle] pub extern "C" fn nb_storage_request_selection_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbStorageRequest) };ret_str(serde_json::to_string(&r.inner.selection).unwrap_or_default().trim_matches('"').to_string()) }
#[no_mangle] pub extern "C" fn nb_storage_request_os_reserve_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbStorageRequest) };r.inner.os_reserve_gb }
#[no_mangle] pub extern "C" fn nb_storage_request_headroom_percent(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbStorageRequest) };r.inner.headroom_percent as i64 }
#[no_mangle] pub extern "C" fn nb_storage_request_is_perfect(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbStorageRequest) };r.inner.perfect }
#[no_mangle] pub extern "C" fn nb_storage_request_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbStorageRequest) };ret_str(serde_json::json!({"keep": r.inner.keep, "os_reserve_gb": r.inner.os_reserve_gb, "headroom_percent": r.inner.headroom_percent, "perfect": r.inner.perfect}).to_string()) }
#[no_mangle] pub extern "C" fn nb_storage_estimate_estimate(fits: *mut c_void, request: *mut c_void) -> *mut c_void { { if fits.is_null() || request.is_null() { return std::ptr::null_mut(); } let f = unsafe { &*(fits as *const NbModelFitList) }; let q = unsafe { &*(request as *const NbStorageRequest) }; match storage::estimate_storage(f.inner.clone(), &q.inner) { Ok(e) => NbStorageEstimate::new(e), Err(_) => std::ptr::null_mut() } } }
#[no_mangle] pub extern "C" fn nb_storage_estimate_clone(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbStorageEstimate) };NbStorageEstimate::new(r.inner.clone()) }
#[no_mangle] pub extern "C" fn nb_storage_estimate_selection_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbStorageEstimate) };ret_str(serde_json::to_string(&r.inner.selection).unwrap_or_default().trim_matches('"').to_string()) }
#[no_mangle] pub extern "C" fn nb_storage_estimate_keep_requested(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbStorageEstimate) };r.inner.keep_requested as i64 }
#[no_mangle] pub extern "C" fn nb_storage_estimate_selected_count(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbStorageEstimate) };r.inner.selected_count as i64 }
#[no_mangle] pub extern "C" fn nb_storage_estimate_eligible_count(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbStorageEstimate) };r.inner.eligible_count as i64 }
#[no_mangle] pub extern "C" fn nb_storage_estimate_is_perfect(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbStorageEstimate) };r.inner.perfect }
#[no_mangle] pub extern "C" fn nb_storage_estimate_library_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbStorageEstimate) };r.inner.library_gb }
#[no_mangle] pub extern "C" fn nb_storage_estimate_os_reserve_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbStorageEstimate) };r.inner.os_reserve_gb }
#[no_mangle] pub extern "C" fn nb_storage_estimate_download_scratch_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbStorageEstimate) };r.inner.download_scratch_gb }
#[no_mangle] pub extern "C" fn nb_storage_estimate_headroom_percent(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbStorageEstimate) };r.inner.headroom_percent as i64 }
#[no_mangle] pub extern "C" fn nb_storage_estimate_need_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbStorageEstimate) };r.inner.need_gb }
#[no_mangle] pub extern "C" fn nb_storage_estimate_target_capacity_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbStorageEstimate) };r.inner.target_capacity_gb }
#[no_mangle] pub extern "C" fn nb_storage_estimate_minimum_ssd_gb(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbStorageEstimate) };optu2(r.inner.minimum_ssd_gb) }
#[no_mangle] pub extern "C" fn nb_storage_estimate_suggested_ssd_gb(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbStorageEstimate) };optu2(r.inner.suggested_ssd_gb) }
#[no_mangle] pub extern "C" fn nb_storage_estimate_estimate_notice(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbStorageEstimate) };ret_str(r.inner.estimate_notice.clone()) }
#[no_mangle] pub extern "C" fn nb_storage_estimate_warnings_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbStorageEstimate) };ret_json(&r.inner.warnings) }
#[no_mangle] pub extern "C" fn nb_storage_estimate_model_count(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbStorageEstimate) };r.inner.models.len() as i64 }
#[no_mangle] pub extern "C" fn nb_storage_estimate_model_name_at(handle: *mut c_void, index: i64) -> *const c_char { let r = unsafe { &*(handle as *const NbStorageEstimate) };match r.inner.models.get(index.max(0) as usize) { Some(m) => ret_str(m.name.clone()), None => ret_str(String::new()) } }
#[no_mangle] pub extern "C" fn nb_storage_estimate_model_disk_gb_at(handle: *mut c_void, index: i64) -> f64 { let r = unsafe { &*(handle as *const NbStorageEstimate) };r.inner.models.get(index.max(0) as usize).map(|m| m.disk_size_gb).unwrap_or(0.0) }
#[no_mangle] pub extern "C" fn nb_storage_estimate_models_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbStorageEstimate) };ret_json(&r.inner.models) }
#[no_mangle] pub extern "C" fn nb_storage_estimate_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbStorageEstimate) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_installed_index_empty() -> *mut c_void { NbInstalledIndex::new(InstalledIndex::empty()) }
#[no_mangle] pub extern "C" fn nb_installed_index_detect_all() -> *mut c_void { NbInstalledIndex::new(InstalledIndex::detect_all()) }
#[no_mangle] pub extern "C" fn nb_installed_index_clone(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbInstalledIndex) };NbInstalledIndex::new(r.inner.clone()) }
#[no_mangle] pub extern "C" fn nb_installed_index_is_installed(handle: *mut c_void, model: *mut c_void) -> bool { { if handle.is_null() || model.is_null() { return false; } let r = unsafe { &*(handle as *const NbInstalledIndex) }; let m = unsafe { &*(model as *const NbLlmModel) }; r.inner.is_installed(&m.inner) } }
#[no_mangle] pub extern "C" fn nb_installed_index_installed_providers_json(handle: *mut c_void, model: *mut c_void) -> *const c_char { { if handle.is_null() || model.is_null() { return ret_str("[]".to_string()); } let r = unsafe { &*(handle as *const NbInstalledIndex) }; let m = unsafe { &*(model as *const NbLlmModel) }; ret_json(&r.inner.installed_providers(&m.inner)) } }
#[no_mangle] pub extern "C" fn nb_installed_index_ollama_count(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbInstalledIndex) };r.inner.ollama_count as i64 }
#[no_mangle] pub extern "C" fn nb_installed_index_mlx_count(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbInstalledIndex) };r.inner.mlx.len() as i64 }
#[no_mangle] pub extern "C" fn nb_installed_index_llamacpp_count(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbInstalledIndex) };r.inner.llamacpp_count as i64 }
#[no_mangle] pub extern "C" fn nb_installed_index_docker_mr_count(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbInstalledIndex) };r.inner.docker_mr_count as i64 }
#[no_mangle] pub extern "C" fn nb_installed_index_lmstudio_count(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbInstalledIndex) };r.inner.lmstudio_count as i64 }
#[no_mangle] pub extern "C" fn nb_installed_index_vllm_count(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbInstalledIndex) };r.inner.vllm_count as i64 }
#[no_mangle] pub extern "C" fn nb_installed_index_ramalama_count(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbInstalledIndex) };r.inner.ramalama_count as i64 }
#[no_mangle] pub extern "C" fn nb_installed_index_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbInstalledIndex) };ret_str(serde_json::json!({"ollama": r.inner.ollama_count, "mlx": r.inner.mlx.len(), "llamacpp": r.inner.llamacpp_count, "docker_mr": r.inner.docker_mr_count, "lmstudio": r.inner.lmstudio_count, "vllm": r.inner.vllm_count, "ramalama": r.inner.ramalama_count}).to_string()) }
#[no_mangle] pub extern "C" fn nb_hardware_profile_parse(text: *const c_char) -> *mut c_void { match HardwareProfile::parse(&cs(text)) { Ok(p) => NbHardwareProfile::new(p), Err(_) => std::ptr::null_mut() } }
#[no_mangle] pub extern "C" fn nb_hardware_profile_load_file(path: *const c_char) -> *mut c_void { match hwprofile::load_file(std::path::Path::new(&cs(path))) { Ok(p) => NbHardwareProfile::new(p), Err(_) => std::ptr::null_mut() } }
#[no_mangle] pub extern "C" fn nb_hardware_profile_clone(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbHardwareProfile) };NbHardwareProfile::new(r.inner.clone()) }
#[no_mangle] pub extern "C" fn nb_hardware_profile_name(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbHardwareProfile) };ret_str(r.inner.name.clone()) }
#[no_mangle] pub extern "C" fn nb_hardware_profile_schema_version(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbHardwareProfile) };r.inner.schema_version as i64 }
#[no_mangle] pub extern "C" fn nb_hardware_profile_total_ram_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbHardwareProfile) };r.inner.hardware.total_ram_gb }
#[no_mangle] pub extern "C" fn nb_hardware_profile_gpu_vram_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbHardwareProfile) };optf(r.inner.hardware.gpu_vram_gb) }
#[no_mangle] pub extern "C" fn nb_hardware_profile_is_unified_memory(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbHardwareProfile) };r.inner.hardware.unified_memory }
#[no_mangle] pub extern "C" fn nb_hardware_profile_gpu_name_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbHardwareProfile) };ret_str(r.inner.hardware.gpu_name.clone().unwrap_or_default()) }
#[no_mangle] pub extern "C" fn nb_hardware_profile_cpu_name_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbHardwareProfile) };ret_str(r.inner.hardware.cpu_name.clone().unwrap_or_default()) }
#[no_mangle] pub extern "C" fn nb_hardware_profile_gpu_count(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbHardwareProfile) };r.inner.hardware.gpu_count.map(|x| x as i64).unwrap_or(-1) }
#[no_mangle] pub extern "C" fn nb_hardware_profile_gpu_bandwidth_gbps(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbHardwareProfile) };optf(r.inner.hardware.gpu_memory_bandwidth_gbps) }
#[no_mangle] pub extern "C" fn nb_hardware_profile_ddr_bandwidth_gbps(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbHardwareProfile) };optf(r.inner.hardware.ddr_bandwidth_gbps) }
#[no_mangle] pub extern "C" fn nb_hardware_profile_validate_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbHardwareProfile) };match r.inner.validate() { Ok(()) => ret_str("{\"ok\":true}".to_string()), Err(e) => ret_str(serde_json::json!({"ok": false, "error": e}).to_string()) } }
#[no_mangle] pub extern "C" fn nb_hardware_profile_apply_to_specs(handle: *mut c_void, specs: *mut c_void) -> *mut c_void { { if handle.is_null() || specs.is_null() { return std::ptr::null_mut(); } let r = unsafe { &*(handle as *const NbHardwareProfile) }; let s = unsafe { &*(specs as *const NbSystemSpecs) }; NbSystemSpecs::new(r.inner.apply_to_specs(s.inner.clone())) } }
#[no_mangle] pub extern "C" fn nb_hardware_profile_apply_to_config(handle: *mut c_void, config: *mut c_void) -> () { { if handle.is_null() || config.is_null() { return; } let r = unsafe { &*(handle as *const NbHardwareProfile) }; let c = unsafe { &mut *(config as *mut NbCalcConfig) }; r.inner.apply_to_config(&mut c.inner); } }
#[no_mangle] pub extern "C" fn nb_hardware_profile_apply(handle: *mut c_void, specs: *mut c_void, config: *mut c_void) -> *mut c_void { { if handle.is_null() || specs.is_null() || config.is_null() { return std::ptr::null_mut(); } let r = unsafe { &*(handle as *const NbHardwareProfile) }; let s = unsafe { &*(specs as *const NbSystemSpecs) }; let c = unsafe { &mut *(config as *mut NbCalcConfig) }; NbSystemSpecs::new(r.inner.apply(s.inner.clone(), &mut c.inner)) } }
#[no_mangle] pub extern "C" fn nb_hardware_profile_hardware(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbHardwareProfile) };NbProfileHardware::new(r.inner.hardware.clone()) }
#[no_mangle] pub extern "C" fn nb_hardware_profile_matcher(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbHardwareProfile) };match &r.inner.matcher { Some(m) => NbProfileMatch::new(m.clone()), None => std::ptr::null_mut() } }
#[no_mangle] pub extern "C" fn nb_hardware_profile_calibration_count(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbHardwareProfile) };r.inner.calibration.len() as i64 }
#[no_mangle] pub extern "C" fn nb_hardware_profile_calibration_at(handle: *mut c_void, index: i64) -> *mut c_void { let r = unsafe { &*(handle as *const NbHardwareProfile) };match r.inner.calibration.get(index.max(0) as usize) { Some(c) => NbCalibrationEntry::new(c.clone()), None => std::ptr::null_mut() } }
#[no_mangle] pub extern "C" fn nb_hardware_profile_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbHardwareProfile) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_profile_hardware_from_profile(profile: *mut c_void) -> *mut c_void { { if profile.is_null() { return std::ptr::null_mut(); } let p = unsafe { &*(profile as *const NbHardwareProfile) }; NbProfileHardware::new(p.inner.hardware.clone()) } }
#[no_mangle] pub extern "C" fn nb_profile_hardware_clone(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbProfileHardware) };NbProfileHardware::new(r.inner.clone()) }
#[no_mangle] pub extern "C" fn nb_profile_hardware_total_ram_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbProfileHardware) };r.inner.total_ram_gb }
#[no_mangle] pub extern "C" fn nb_profile_hardware_is_unified_memory(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbProfileHardware) };r.inner.unified_memory }
#[no_mangle] pub extern "C" fn nb_profile_hardware_cpu_name_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbProfileHardware) };ret_str(r.inner.cpu_name.clone().unwrap_or_default()) }
#[no_mangle] pub extern "C" fn nb_profile_hardware_gpu_name_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbProfileHardware) };ret_str(r.inner.gpu_name.clone().unwrap_or_default()) }
#[no_mangle] pub extern "C" fn nb_profile_hardware_gpu_vram_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbProfileHardware) };optf(r.inner.gpu_vram_gb) }
#[no_mangle] pub extern "C" fn nb_profile_hardware_gpu_count(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbProfileHardware) };r.inner.gpu_count.map(|x| x as i64).unwrap_or(-1) }
#[no_mangle] pub extern "C" fn nb_profile_hardware_gpu_bandwidth_gbps(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbProfileHardware) };optf(r.inner.gpu_memory_bandwidth_gbps) }
#[no_mangle] pub extern "C" fn nb_profile_hardware_ddr_bandwidth_gbps(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbProfileHardware) };optf(r.inner.ddr_bandwidth_gbps) }
#[no_mangle] pub extern "C" fn nb_profile_hardware_gpu_compute_tflops_fp16(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbProfileHardware) };optf(r.inner.gpu_compute_tflops_fp16) }
#[no_mangle] pub extern "C" fn nb_profile_hardware_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbProfileHardware) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_profile_match_from_profile(profile: *mut c_void) -> *mut c_void { { if profile.is_null() { return std::ptr::null_mut(); } let p = unsafe { &*(profile as *const NbHardwareProfile) }; match &p.inner.matcher { Some(m) => NbProfileMatch::new(m.clone()), None => std::ptr::null_mut() } } }
#[no_mangle] pub extern "C" fn nb_profile_match_gpu_name_contains(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbProfileMatch) };ret_str(r.inner.gpu_name_contains.clone()) }
#[no_mangle] pub extern "C" fn nb_profile_match_has_matcher(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbProfileMatch) };r.inner.gpu_name_contains.len() > 0 }
#[no_mangle] pub extern "C" fn nb_profile_match_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbProfileMatch) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_profile_estimation_from_profile(profile: *mut c_void) -> *mut c_void { { if profile.is_null() { return std::ptr::null_mut(); } let p = unsafe { &*(profile as *const NbHardwareProfile) }; match &p.inner.estimation { Some(e) => NbProfileEstimation::new(e.clone()), None => NbProfileEstimation::new(ProfileEstimation{efficiency: None, run_mode_factors: None, unknown: Default::default()}) } } }
#[no_mangle] pub extern "C" fn nb_profile_estimation_efficiency(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbProfileEstimation) };optf(r.inner.efficiency) }
#[no_mangle] pub extern "C" fn nb_profile_estimation_has_estimation(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbProfileEstimation) };r.inner.efficiency.is_some() || r.inner.run_mode_factors.is_some() }
#[no_mangle] pub extern "C" fn nb_profile_estimation_run_mode_factors(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbProfileEstimation) };match &r.inner.run_mode_factors { Some(f) => NbProfileRunModeFactors::new(f.clone()), None => std::ptr::null_mut() } }
#[no_mangle] pub extern "C" fn nb_profile_estimation_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbProfileEstimation) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_profile_run_mode_factors_gpu(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbProfileRunModeFactors) };optf(r.inner.gpu) }
#[no_mangle] pub extern "C" fn nb_profile_run_mode_factors_tensor_parallel(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbProfileRunModeFactors) };optf(r.inner.tensor_parallel) }
#[no_mangle] pub extern "C" fn nb_profile_run_mode_factors_moe_offload(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbProfileRunModeFactors) };optf(r.inner.moe_offload) }
#[no_mangle] pub extern "C" fn nb_profile_run_mode_factors_cpu_offload(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbProfileRunModeFactors) };optf(r.inner.cpu_offload) }
#[no_mangle] pub extern "C" fn nb_profile_run_mode_factors_cpu_only(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbProfileRunModeFactors) };optf(r.inner.cpu_only) }
#[no_mangle] pub extern "C" fn nb_profile_run_mode_factors_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbProfileRunModeFactors) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_calibration_entry_clone(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbCalibrationEntry) };NbCalibrationEntry::new(r.inner.clone()) }
#[no_mangle] pub extern "C" fn nb_calibration_entry_model(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbCalibrationEntry) };ret_str(r.inner.model.clone()) }
#[no_mangle] pub extern "C" fn nb_calibration_entry_quant_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbCalibrationEntry) };ret_str(r.inner.quant.clone().unwrap_or_default()) }
#[no_mangle] pub extern "C" fn nb_calibration_entry_run_mode_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbCalibrationEntry) };ret_str(r.inner.run_mode.clone().unwrap_or_default()) }
#[no_mangle] pub extern "C" fn nb_calibration_entry_measured_tps(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbCalibrationEntry) };r.inner.measured_tps }
#[no_mangle] pub extern "C" fn nb_calibration_entry_source_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbCalibrationEntry) };ret_str(r.inner.source.clone().unwrap_or_default()) }
#[no_mangle] pub extern "C" fn nb_calibration_entry_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbCalibrationEntry) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_loaded_profile_find(name: *const c_char) -> *mut c_void { match hwprofile::find(&cs(name)) { Some(p) => NbLoadedProfile::new(p), None => std::ptr::null_mut() } }
#[no_mangle] pub extern "C" fn nb_loaded_profile_resolve(selector: *const c_char) -> *mut c_void { match hwprofile::resolve(&cs(selector)) { Ok(p) => NbLoadedProfile::new(p), Err(_) => std::ptr::null_mut() } }
#[no_mangle] pub extern "C" fn nb_loaded_profile_clone(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbLoadedProfile) };NbLoadedProfile::new(r.inner.clone()) }
#[no_mangle] pub extern "C" fn nb_loaded_profile_origin_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbLoadedProfile) };ret_str(r.inner.origin.label()) }
#[no_mangle] pub extern "C" fn nb_loaded_profile_profile_name(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbLoadedProfile) };ret_str(r.inner.profile.name.clone()) }
#[no_mangle] pub extern "C" fn nb_loaded_profile_profile(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbLoadedProfile) };NbHardwareProfile::new(r.inner.profile.clone()) }
#[no_mangle] pub extern "C" fn nb_loaded_profile_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbLoadedProfile) };ret_str(serde_json::json!({"origin": r.inner.origin.label(), "name": r.inner.profile.name}).to_string()) }
#[no_mangle] pub extern "C" fn nb_profile_catalog_catalog() -> *mut c_void { NbProfileCatalog::new(hwprofile::catalog()) }
#[no_mangle] pub extern "C" fn nb_profile_catalog_clone(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbProfileCatalog) };NbProfileCatalog::new(r.inner.clone()) }
#[no_mangle] pub extern "C" fn nb_profile_catalog_profile_count(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbProfileCatalog) };r.inner.profiles.len() as i64 }
#[no_mangle] pub extern "C" fn nb_profile_catalog_profile_name_at(handle: *mut c_void, index: i64) -> *const c_char { let r = unsafe { &*(handle as *const NbProfileCatalog) };match r.inner.profiles.get(index.max(0) as usize) { Some(p) => ret_str(p.profile.name.clone()), None => ret_str(String::new()) } }
#[no_mangle] pub extern "C" fn nb_profile_catalog_profile_at(handle: *mut c_void, index: i64) -> *mut c_void { let r = unsafe { &*(handle as *const NbProfileCatalog) };match r.inner.profiles.get(index.max(0) as usize) { Some(p) => NbHardwareProfile::new(p.profile.clone()), None => std::ptr::null_mut() } }
#[no_mangle] pub extern "C" fn nb_profile_catalog_loaded_at(handle: *mut c_void, index: i64) -> *mut c_void { let r = unsafe { &*(handle as *const NbProfileCatalog) };match r.inner.profiles.get(index.max(0) as usize) { Some(p) => NbLoadedProfile::new(p.clone()), None => std::ptr::null_mut() } }
#[no_mangle] pub extern "C" fn nb_profile_catalog_error_count(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbProfileCatalog) };r.inner.errors.len() as i64 }
#[no_mangle] pub extern "C" fn nb_profile_catalog_errors_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbProfileCatalog) };ret_json(&r.inner.errors.iter().map(|(p,e)| serde_json::json!({"path": p.display().to_string(), "error": e})).collect::<Vec<_>>()) }
#[no_mangle] pub extern "C" fn nb_profile_catalog_names_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbProfileCatalog) };ret_json(&r.inner.profiles.iter().map(|p| p.profile.name.clone()).collect::<Vec<_>>()) }
#[no_mangle] pub extern "C" fn nb_profile_catalog_find(handle: *mut c_void, name: *const c_char) -> *mut c_void { let r = unsafe { &*(handle as *const NbProfileCatalog) };match r.inner.profiles.iter().find(|p| p.profile.name == cs(name)) { Some(p) => NbLoadedProfile::new(p.clone()), None => std::ptr::null_mut() } }
#[no_mangle] pub extern "C" fn nb_profile_catalog_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbProfileCatalog) };ret_str(serde_json::json!({"profiles": r.inner.profiles.len(), "errors": r.inner.errors.len()}).to_string()) }
#[no_mangle] pub extern "C" fn nb_concurrency_estimate_estimate(model: *mut c_void, poolGb: f64, quant: *const c_char, kv: *const c_char, contexts: *const c_char, runMode: i64, ctxCap: i64) -> *mut c_void { { if model.is_null() { return std::ptr::null_mut(); } let m = unsafe { &*(model as *const NbLlmModel) }; NbConcurrencyEstimate::new(concurrency::estimate_concurrency(&m.inner, poolGb, &cs(quant), kv_of(&cs(kv)), &parse_ctxs(&cs(contexts)), run_mode_of(runMode), ctx_of(ctxCap))) } }
#[no_mangle] pub extern "C" fn nb_concurrency_estimate_estimate_fit(fit: *mut c_void, specs: *mut c_void, quant: *const c_char, kv: *const c_char, contexts: *const c_char, ctxCap: i64) -> *mut c_void { { if fit.is_null() || specs.is_null() { return std::ptr::null_mut(); } let f = unsafe { &*(fit as *const NbModelFit) }; let s = unsafe { &*(specs as *const NbSystemSpecs) }; NbConcurrencyEstimate::new(concurrency::estimate_fit_concurrency(&f.inner, &s.inner, &cs(quant), kv_of(&cs(kv)), &parse_ctxs(&cs(contexts)), ctx_of(ctxCap))) } }
#[no_mangle] pub extern "C" fn nb_concurrency_estimate_clone(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbConcurrencyEstimate) };NbConcurrencyEstimate::new(r.inner.clone()) }
#[no_mangle] pub extern "C" fn nb_concurrency_estimate_pool_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbConcurrencyEstimate) };r.inner.pool_gb }
#[no_mangle] pub extern "C" fn nb_concurrency_estimate_weights_resident_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbConcurrencyEstimate) };r.inner.weights_resident_gb }
#[no_mangle] pub extern "C" fn nb_concurrency_estimate_kv_budget_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbConcurrencyEstimate) };r.inner.kv_budget_gb }
#[no_mangle] pub extern "C" fn nb_concurrency_estimate_per_session_recurrent_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbConcurrencyEstimate) };r.inner.per_session_recurrent_gb }
#[no_mangle] pub extern "C" fn nb_concurrency_estimate_quant_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbConcurrencyEstimate) };ret_str(r.inner.quant.clone()) }
#[no_mangle] pub extern "C" fn nb_concurrency_estimate_kv_quant_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbConcurrencyEstimate) };ret_str(r.inner.kv_quant.label().to_string()) }
#[no_mangle] pub extern "C" fn nb_concurrency_estimate_native_context(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbConcurrencyEstimate) };r.inner.native_context as i64 }
#[no_mangle] pub extern "C" fn nb_concurrency_estimate_ladder_count(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbConcurrencyEstimate) };r.inner.ladder.len() as i64 }
#[no_mangle] pub extern "C" fn nb_concurrency_estimate_ladder_at(handle: *mut c_void, index: i64) -> *mut c_void { let r = unsafe { &*(handle as *const NbConcurrencyEstimate) };match r.inner.ladder.get(index.max(0) as usize) { Some(s) => NbConcurrencySlot::new(s.clone()), None => std::ptr::null_mut() } }
#[no_mangle] pub extern "C" fn nb_concurrency_estimate_max_context_for(handle: *mut c_void, users: i64) -> i64 { let r = unsafe { &*(handle as *const NbConcurrencyEstimate) };match r.inner.max_context_for(users.max(0) as u32) { Some(v) => v as i64, None => -1 } }
#[no_mangle] pub extern "C" fn nb_concurrency_estimate_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbConcurrencyEstimate) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_concurrency_slot_clone(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbConcurrencySlot) };NbConcurrencySlot::new(r.inner.clone()) }
#[no_mangle] pub extern "C" fn nb_concurrency_slot_requested_context(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbConcurrencySlot) };r.inner.requested_context as i64 }
#[no_mangle] pub extern "C" fn nb_concurrency_slot_effective_context(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbConcurrencySlot) };r.inner.effective_context as i64 }
#[no_mangle] pub extern "C" fn nb_concurrency_slot_is_clamped(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbConcurrencySlot) };r.inner.clamped }
#[no_mangle] pub extern "C" fn nb_concurrency_slot_per_session_kv_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbConcurrencySlot) };r.inner.per_session_kv_gb }
#[no_mangle] pub extern "C" fn nb_concurrency_slot_max_sessions(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbConcurrencySlot) };r.inner.max_sessions as i64 }
#[no_mangle] pub extern "C" fn nb_concurrency_slot_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbConcurrencySlot) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_instance_pools_pools_for(specs: *mut c_void, runtime: i64, runMode: i64) -> *mut c_void { { if specs.is_null() { return std::ptr::null_mut(); } let s = unsafe { &*(specs as *const NbSystemSpecs) }; NbInstancePools::new(concurrency::instance_pools(&s.inner, runtime_of(runtime), run_mode_of(runMode))) } }
#[no_mangle] pub extern "C" fn nb_instance_pools_clone(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbInstancePools) };NbInstancePools::new(r.inner.clone()) }
#[no_mangle] pub extern "C" fn nb_instance_pools_kind_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbInstancePools) };ret_str(format!("{:?}", r.inner.kind)) }
#[no_mangle] pub extern "C" fn nb_instance_pools_basis_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbInstancePools) };ret_str(format!("{:?}", r.inner.basis)) }
#[no_mangle] pub extern "C" fn nb_instance_pools_pools_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbInstancePools) };ret_json(&r.inner.pools_gb) }
#[no_mangle] pub extern "C" fn nb_instance_pools_is_pooled_fallback(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbInstancePools) };r.inner.pooled_fallback }
#[no_mangle] pub extern "C" fn nb_instance_pools_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbInstancePools) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_instances_estimate_estimate_fit(model: *mut c_void, specs: *mut c_void, quants: *const c_char, kv: *const c_char, requestedContext: i64, ctxCap: i64) -> *mut c_void { { if model.is_null() || specs.is_null() { return std::ptr::null_mut(); } let m = unsafe { &*(model as *const NbLlmModel) }; let s = unsafe { &*(specs as *const NbSystemSpecs) }; NbInstancesEstimate::new(concurrency::estimate_fit_instances(&m.inner, &s.inner, &parse_quants(&cs(quants)), kv_of(&cs(kv)), requestedContext.max(0) as u32, ctx_of(ctxCap))) } }
#[no_mangle] pub extern "C" fn nb_instances_estimate_clone(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbInstancesEstimate) };NbInstancesEstimate::new(r.inner.clone()) }
#[no_mangle] pub extern "C" fn nb_instances_estimate_requested_context(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbInstancesEstimate) };r.inner.requested_context as i64 }
#[no_mangle] pub extern "C" fn nb_instances_estimate_effective_context(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbInstancesEstimate) };r.inner.effective_context as i64 }
#[no_mangle] pub extern "C" fn nb_instances_estimate_is_clamped(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbInstancesEstimate) };r.inner.clamped }
#[no_mangle] pub extern "C" fn nb_instances_estimate_native_context(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbInstancesEstimate) };r.inner.native_context as i64 }
#[no_mangle] pub extern "C" fn nb_instances_estimate_kv_quant_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbInstancesEstimate) };ret_str(r.inner.kv_quant.label().to_string()) }
#[no_mangle] pub extern "C" fn nb_instances_estimate_pool_kind_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbInstancesEstimate) };ret_str(format!("{:?}", r.inner.pool_kind)) }
#[no_mangle] pub extern "C" fn nb_instances_estimate_pools_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbInstancesEstimate) };ret_json(&r.inner.pools_gb) }
#[no_mangle] pub extern "C" fn nb_instances_estimate_is_pooled_fallback(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbInstancesEstimate) };r.inner.pooled_fallback }
#[no_mangle] pub extern "C" fn nb_instances_estimate_row_count(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbInstancesEstimate) };r.inner.rows.len() as i64 }
#[no_mangle] pub extern "C" fn nb_instances_estimate_row_at(handle: *mut c_void, index: i64) -> *mut c_void { let r = unsafe { &*(handle as *const NbInstancesEstimate) };match r.inner.rows.get(index.max(0) as usize) { Some(row) => NbInstanceRow::new(row.clone()), None => std::ptr::null_mut() } }
#[no_mangle] pub extern "C" fn nb_instances_estimate_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbInstancesEstimate) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_instance_row_clone(handle: *mut c_void) -> *mut c_void { let r = unsafe { &*(handle as *const NbInstanceRow) };NbInstanceRow::new(r.inner.clone()) }
#[no_mangle] pub extern "C" fn nb_instance_row_quant_str(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbInstanceRow) };ret_str(r.inner.quant.clone()) }
#[no_mangle] pub extern "C" fn nb_instance_row_per_instance_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbInstanceRow) };r.inner.per_instance_gb }
#[no_mangle] pub extern "C" fn nb_instance_row_instances(handle: *mut c_void) -> i64 { let r = unsafe { &*(handle as *const NbInstanceRow) };r.inner.instances as i64 }
#[no_mangle] pub extern "C" fn nb_instance_row_is_pooled(handle: *mut c_void) -> bool { let r = unsafe { &*(handle as *const NbInstanceRow) };r.inner.pooled }
#[no_mangle] pub extern "C" fn nb_instance_row_left_over_gb(handle: *mut c_void) -> f64 { let r = unsafe { &*(handle as *const NbInstanceRow) };r.inner.left_over_gb }
#[no_mangle] pub extern "C" fn nb_instance_row_per_pool_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbInstanceRow) };ret_json(&r.inner.per_pool) }
#[no_mangle] pub extern "C" fn nb_instance_row_to_json(handle: *mut c_void) -> *const c_char { let r = unsafe { &*(handle as *const NbInstanceRow) };ret_json(&r.inner) }
#[no_mangle] pub extern "C" fn nb_ollamaprovider_installed_snapshot_json(handle: *mut c_void) -> *const c_char { { match prov_ref(handle) { Some(ProviderInner::Ollama(x)) => { let s = x.installed_snapshot(); ret_str(serde_json::json!({"tags": s.tags.iter().cloned().collect::<Vec<_>>(), "matching_names": s.matching_names.iter().cloned().collect::<Vec<_>>(), "count": s.count}).to_string()) }, _ => ret_str("{}".to_string()) } } }
#[no_mangle] pub extern "C" fn nb_ollamaprovider_installed_models_counted_json(handle: *mut c_void) -> *const c_char { { match prov_ref(handle) { Some(ProviderInner::Ollama(x)) => { let (s,c) = x.installed_models_counted(); ret_str(counted_json(&s,c)) }, _ => ret_str("{}".to_string()) } } }
#[no_mangle] pub extern "C" fn nb_ollamaprovider_has_remote_tag(handle: *mut c_void, modelTag: *const c_char) -> bool { { match prov_ref(handle) { Some(ProviderInner::Ollama(x)) => x.has_remote_tag(&cs(modelTag)), _ => false } } }
#[no_mangle] pub extern "C" fn nb_ollamaprovider_delete_model(handle: *mut c_void, modelTag: *const c_char) -> *const c_char { { match prov_ref(handle) { Some(ProviderInner::Ollama(x)) => match x.delete_model(&cs(modelTag)) { Ok(()) => ret_str("{\"ok\":true}".to_string()), Err(e) => ret_str(serde_json::json!({"error": e}).to_string()) }, _ => ret_str("{}".to_string()) } } }
#[no_mangle] pub extern "C" fn nb_mlxprovider_installed_models_counted_json(handle: *mut c_void) -> *const c_char { { match prov_ref(handle) { Some(ProviderInner::Mlx(x)) => { let s = x.installed_models(); let c = s.len(); ret_str(counted_json(&s,c)) }, _ => ret_str("{}".to_string()) } } }
#[no_mangle] pub extern "C" fn nb_llamacppprovider_installed_models_counted_json(handle: *mut c_void) -> *const c_char { { match prov_ref(handle) { Some(ProviderInner::LlamaCpp(x)) => { let (s,c) = x.installed_models_counted(); ret_str(counted_json(&s,c)) }, _ => ret_str("{}".to_string()) } } }
#[no_mangle] pub extern "C" fn nb_llamacppprovider_models_dir(handle: *mut c_void) -> *const c_char { { match prov_ref(handle) { Some(ProviderInner::LlamaCpp(x)) => ret_str(x.models_dir().display().to_string()), _ => ret_str(String::new()) } } }
#[no_mangle] pub extern "C" fn nb_llamacppprovider_llama_cli_path(handle: *mut c_void) -> *const c_char { { match prov_ref(handle) { Some(ProviderInner::LlamaCpp(x)) => ret_str(x.llama_cli_path().unwrap_or("").to_string()), _ => ret_str(String::new()) } } }
#[no_mangle] pub extern "C" fn nb_llamacppprovider_llama_server_path(handle: *mut c_void) -> *const c_char { { match prov_ref(handle) { Some(ProviderInner::LlamaCpp(x)) => ret_str(x.llama_server_path().unwrap_or("").to_string()), _ => ret_str(String::new()) } } }
#[no_mangle] pub extern "C" fn nb_llamacppprovider_binary_style_str(handle: *mut c_void) -> *const c_char { { match prov_ref(handle) { Some(ProviderInner::LlamaCpp(x)) => ret_str(format!("{:?}", x.binary_style())), _ => ret_str(String::new()) } } }
#[no_mangle] pub extern "C" fn nb_llamacppprovider_is_server_running(handle: *mut c_void) -> bool { { match prov_ref(handle) { Some(ProviderInner::LlamaCpp(x)) => x.server_running(), _ => false } } }
#[no_mangle] pub extern "C" fn nb_llamacppprovider_detection_hint(handle: *mut c_void) -> *const c_char { { match prov_ref(handle) { Some(ProviderInner::LlamaCpp(x)) => ret_str(x.detection_hint().to_string()), _ => ret_str(String::new()) } } }
#[no_mangle] pub extern "C" fn nb_llamacppprovider_list_gguf_files_json(handle: *mut c_void) -> *const c_char { { match prov_ref(handle) { Some(ProviderInner::LlamaCpp(x)) => ret_json(&x.list_gguf_files().iter().map(|p| p.display().to_string()).collect::<Vec<_>>()), _ => ret_str("[]".to_string()) } } }
#[no_mangle] pub extern "C" fn nb_llamacppprovider_gguf_file_count(handle: *mut c_void) -> i64 { { match prov_ref(handle) { Some(ProviderInner::LlamaCpp(x)) => x.list_gguf_files().len() as i64, _ => 0 } } }
#[no_mangle] pub extern "C" fn nb_llamacppprovider_delete_model(handle: *mut c_void, modelTag: *const c_char) -> *const c_char { { match prov_ref(handle) { Some(ProviderInner::LlamaCpp(x)) => match x.delete_model(&cs(modelTag)) { Ok(()) => ret_str("{\"ok\":true}".to_string()), Err(e) => ret_str(serde_json::json!({"error": e}).to_string()) }, _ => ret_str("{}".to_string()) } } }
#[no_mangle] pub extern "C" fn nb_lmstudioprovider_installed_models_counted_json(handle: *mut c_void) -> *const c_char { { match prov_ref(handle) { Some(ProviderInner::LmStudio(x)) => { let (s,c) = x.installed_models_counted(); ret_str(counted_json(&s,c)) }, _ => ret_str("{}".to_string()) } } }
#[no_mangle] pub extern "C" fn nb_lmstudioprovider_is_app_installed(handle: *mut c_void) -> bool { providers::lmstudio_app_installed() }
#[no_mangle] pub extern "C" fn nb_lmstudioprovider_scan_models_dir_json(handle: *mut c_void) -> *const c_char { { let (s,c) = providers::scan_lmstudio_models_dir(); ret_str(counted_json(&s,c)) } }
#[no_mangle] pub extern "C" fn nb_vllmprovider_installed_models_counted_json(handle: *mut c_void) -> *const c_char { { match prov_ref(handle) { Some(ProviderInner::Vllm(x)) => { let (s,c) = x.installed_models_counted(); ret_str(counted_json(&s,c)) }, _ => ret_str("{}".to_string()) } } }
#[no_mangle] pub extern "C" fn nb_ramalamaprovider_installed_models_counted_json(handle: *mut c_void) -> *const c_char { { match prov_ref(handle) { Some(ProviderInner::RamaLama(x)) => { let (s,c) = x.installed_models_counted(); ret_str(counted_json(&s,c)) }, _ => ret_str("{}".to_string()) } } }
#[no_mangle] pub extern "C" fn nb_dockermodelrunnerprovider_installed_models_counted_json(handle: *mut c_void) -> *const c_char { { match prov_ref(handle) { Some(ProviderInner::Docker(x)) => { let (s,c) = x.installed_models_counted(); ret_str(counted_json(&s,c)) }, _ => ret_str("{}".to_string()) } } }
#[no_mangle] pub extern "C" fn nb_dockermodelrunnerprovider_is_desktop_installed(handle: *mut c_void) -> bool { providers::docker_desktop_installed() }
#[no_mangle] pub extern "C" fn nb_json_handle_from_json(json: *const c_char) -> *mut c_void { NbJsonHandle::new(JsonHandle(cs(json))) }
#[no_mangle] pub extern "C" fn nb_json_handle_to_json(handle: *mut c_void) -> *const c_char { { if handle.is_null() { return ret_str(String::new()); } let r = unsafe { &*(handle as *const NbJsonHandle) }; ret_str(r.inner.0.clone()) } }
#[no_mangle] pub extern "C" fn nb_json_handle_json_length(handle: *mut c_void) -> i64 { { if handle.is_null() { return 0; } let r = unsafe { &*(handle as *const NbJsonHandle) }; r.inner.0.len() as i64 } }
#[no_mangle] pub extern "C" fn nb_llmfit_version() -> *const c_char { ret_str(env!("CARGO_PKG_VERSION").to_string()) }
#[no_mangle] pub extern "C" fn nb_llmfit_quant_bpp(quant: *const c_char) -> f64 { models::quant_bpp(&cs(quant)) }
#[no_mangle] pub extern "C" fn nb_llmfit_quant_speed_multiplier(quant: *const c_char) -> f64 { models::quant_speed_multiplier(&cs(quant)) }
#[no_mangle] pub extern "C" fn nb_llmfit_quant_bytes_per_param(quant: *const c_char) -> f64 { models::quant_bytes_per_param(&cs(quant)) }
#[no_mangle] pub extern "C" fn nb_llmfit_quant_quality_penalty(quant: *const c_char) -> f64 { models::quant_quality_penalty(&cs(quant)) }
#[no_mangle] pub extern "C" fn nb_llmfit_quant_is_recognized(quant: *const c_char) -> bool { models::quant_is_recognized(&cs(quant)) }
#[no_mangle] pub extern "C" fn nb_llmfit_is_gguf_quant_label(quant: *const c_char) -> bool { models::is_gguf_quant_label(&cs(quant)) }
#[no_mangle] pub extern "C" fn nb_llmfit_weights_gib(paramsB: f64, bpp: f64) -> f64 { models::weights_gib(paramsB, bpp) }
#[no_mangle] pub extern "C" fn nb_llmfit_normalize_quant(quant: *const c_char) -> *const c_char { ret_str(plan::normalize_quant(&cs(quant)).unwrap_or_default()) }
#[no_mangle] pub extern "C" fn nb_llmfit_kv_bytes_per_element(kv: *const c_char) -> f64 { kv_of(&cs(kv)).bytes_per_element() }
#[no_mangle] pub extern "C" fn nb_llmfit_kv_parse_label(kv: *const c_char) -> *const c_char { match KvQuant::parse(&cs(kv)) { Some(k) => ret_str(k.label().to_string()), None => ret_str(String::new()) } }
#[no_mangle] pub extern "C" fn nb_llmfit_parse_storage_size(input: *const c_char) -> f64 { storage::parse_storage_size(&cs(input)).unwrap_or(0.0) }
#[no_mangle] pub extern "C" fn nb_llmfit_parse_memory_size(input: *const c_char) -> f64 { hardware::parse_memory_size(&cs(input)).unwrap_or(0.0) }
#[no_mangle] pub extern "C" fn nb_llmfit_gpu_memory_bandwidth_gbps(name: *const c_char) -> f64 { hardware::gpu_memory_bandwidth_gbps(&cs(name)).unwrap_or(0.0) }
#[no_mangle] pub extern "C" fn nb_llmfit_measured_ram_bandwidth_gbps() -> f64 { hardware::measured_ram_bandwidth_gbps().unwrap_or(0.0) }
#[no_mangle] pub extern "C" fn nb_llmfit_is_running_in_wsl() -> bool { hardware::is_running_in_wsl() }
#[no_mangle] pub extern "C" fn nb_llmfit_gpu_compute_capability_label(gpuName: *const c_char) -> *const c_char { match hardware::gpu_compute_capability(&cs(gpuName)) { Some(cc) => ret_str(hardware::compute_capability_label(cc).to_string()), None => ret_str(String::new()) } }
#[no_mangle] pub extern "C" fn nb_llmfit_quant_kernel_support_code(quant: *const c_char, gpuName: *const c_char) -> *const c_char { ret_str(hardware::quant_kernel_support(&cs(quant), &cs(gpuName)).code().to_string()) }
#[no_mangle] pub extern "C" fn nb_llmfit_effective_kernel_format(quant: *const c_char, modelName: *const c_char) -> *const c_char { ret_str(hardware::effective_kernel_format(&cs(quant), &cs(modelName)).to_string()) }
#[no_mangle] pub extern "C" fn nb_llmfit_ollama_bench_url() -> *const c_char { ret_str(providers::ollama_bench_url()) }
#[no_mangle] pub extern "C" fn nb_llmfit_lmstudio_url() -> *const c_char { ret_str(providers::lmstudio_url()) }
#[no_mangle] pub extern "C" fn nb_llmfit_vllm_url() -> *const c_char { ret_str(providers::vllm_url()) }
#[no_mangle] pub extern "C" fn nb_llmfit_ssd_tiers_gb() -> *const c_char { ret_json(&storage::SSD_TIERS_GB) }
#[no_mangle] pub extern "C" fn nb_llmfit_quant_hierarchy() -> *const c_char { ret_json(&models::QUANT_HIERARCHY) }
#[no_mangle] pub extern "C" fn nb_llmfit_provider_names() -> *const c_char { ret_str("[\"Ollama\",\"MLX\",\"llama.cpp\",\"Docker Model Runner\",\"LM Studio\",\"vLLM\",\"RamaLama\"]".to_string()) }
#[no_mangle] pub extern "C" fn nb_llmfit_analyze_json(model: *mut c_void, specs: *mut c_void, ctx: i64) -> *const c_char { { if model.is_null() || specs.is_null() { return ret_str("{}".to_string()); } let m = unsafe { &*(model as *const NbLlmModel) }; let s = unsafe { &*(specs as *const NbSystemSpecs) }; ret_json(&ModelFit::analyze_with_context_limit(&m.inner, &s.inner, ctx_of(ctx))) } }
#[no_mangle] pub extern "C" fn nb_llmfit_build_fits_json_page(db: *mut c_void, specs: *mut c_void, installed: *mut c_void, ctx: i64, offset: i64, limit: i64) -> *const c_char { { if db.is_null() || specs.is_null() || installed.is_null() { return ret_str("[]".to_string()); } let d = unsafe { &*(db as *const NbModelDatabase) }; let s = unsafe { &*(specs as *const NbSystemSpecs) }; let i = unsafe { &*(installed as *const NbInstalledIndex) }; let fits = llmfit_core::analysis::build_model_fits(&d.inner, &s.inner, &i.inner, ctx_of(ctx), None); let off = offset.max(0) as usize; let lim = if limit <= 0 { 50usize } else { limit as usize }; let end = (off + lim).min(fits.len()); if off > end { ret_str("[]".to_string()) } else { ret_json(&fits[off..end]) } } }
#[no_mangle] pub extern "C" fn nb_llmfit_estimate_plan_json(model: *mut c_void, request: *mut c_void, specs: *mut c_void) -> *const c_char { { if model.is_null() || request.is_null() || specs.is_null() { return ret_str("{}".to_string()); } let m = unsafe { &*(model as *const NbLlmModel) }; let q = unsafe { &*(request as *const NbPlanRequest) }; let s = unsafe { &*(specs as *const NbSystemSpecs) }; match plan::estimate_model_plan(&m.inner, &q.inner, &s.inner) { Ok(e) => ret_json(&e), Err(e) => ret_str(serde_json::json!({"error": e}).to_string()) } } }
#[no_mangle] pub extern "C" fn nb_llmfit_provider_detect_all_json() -> *const c_char { { let idx = InstalledIndex::detect_all(); ret_str(serde_json::json!({"ollama": idx.ollama_count, "mlx": idx.mlx.len(), "llamacpp": idx.llamacpp_count, "docker_mr": idx.docker_mr_count, "lmstudio": idx.lmstudio_count, "vllm": idx.vllm_count, "ramalama": idx.ramalama_count}).to_string()) } }
#[no_mangle] pub extern "C" fn nb_llmfit_resolve_model_selector_json(db: *mut c_void, selector: *const c_char) -> *const c_char { { if db.is_null() { return ret_str("{}".to_string()); } let d = unsafe { &*(db as *const NbModelDatabase) }; match plan::resolve_model_selector(d.inner.get_all_models(), &cs(selector)) { Ok(m) => ret_json(m), Err(e) => ret_str(serde_json::json!({"error": e}).to_string()) } } }
#[no_mangle] pub extern "C" fn nb_llmfit_backend_hidden_count(db: *mut c_void, specs: *mut c_void) -> i64 { { if db.is_null() || specs.is_null() { return 0; } let d = unsafe { &*(db as *const NbModelDatabase) }; let s = unsafe { &*(specs as *const NbSystemSpecs) }; llmfit_core::analysis::backend_hidden_count(d.inner.get_all_models(), &s.inner) as i64 } }
#[no_mangle] pub extern "C" fn nb_llmfit_create_json_handle(json: *const c_char) -> *mut c_void { NbJsonHandle::new(JsonHandle(cs(json))) }

pub mod peripheral;
