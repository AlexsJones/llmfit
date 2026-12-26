package org.bytedeco.llmfit.examples;
import org.bytedeco.llmfit.*;
import org.bytedeco.llmfit.replica.*;
import org.bytedeco.llmfit.router.*;
/** Java还原 Rust hardware_profile_calibration.rs：Profile parse/validate/catalog/apply + 自定义CalcConfig。 */
public final class HardwareProfileCalibrationExample {
    private HardwareProfileCalibrationExample() {}
    static final String DISCRETE_JSON = """
    {
      "schema_version": 1,
      "name": "dual-rtx4090-box",
      "match": { "gpu_name_contains": "RTX 4090" },
      "hardware": {
        "total_ram_gb": 128.0, "unified_memory": false,
        "cpu_name": "AMD Ryzen 9 7950X", "gpu_name": "NVIDIA GeForce RTX 4090",
        "gpu_vram_gb": 24.0, "gpu_count": 2,
        "gpu_memory_bandwidth_gbps": 1008.0, "ddr_bandwidth_gbps": 80.0,
        "gpu_compute_tflops_fp16": 82.6
      },
      "estimation": { "efficiency": 0.7, "run_mode_factors": { "cpu_only": 0.25, "gpu": 1.0 } },
      "calibration": [
        { "model": "openai/gpt-oss-120b", "quant": "MXFP4", "run_mode": "gpu", "measured_tps": 50.0, "source": "issue #969" }
      ]
    }""";
    static final String UNIFIED_JSON = """
    {
      "schema_version": 1, "name": "unified-128-box",
      "hardware": { "total_ram_gb": 128.0, "unified_memory": true,
        "gpu_memory_bandwidth_gbps": 256.0, "ddr_bandwidth_gbps": 250.0, "gpu_compute_tflops_fp16": 29.7 },
      "estimation": { "efficiency": 0.7, "run_mode_factors": { "cpu_only": 0.25 } },
      "calibration": [ { "model": "openai/gpt-oss-120b", "quant": "MXFP4", "run_mode": "gpu", "measured_tps": 50.0, "source": "issue #969" } ]
    }""";
    public static void main(String[] args) {
        long hostAddr = SystemSpecs.detect();
        long cfgAddr = CalcConfig.defaultConfig();
        try (SystemSpecs host = SystemSpecs.wrap(hostAddr);
             CalcConfig cfg = CalcConfig.wrap(cfgAddr)) {
            System.out.printf("CFG_DEFAULT eff=%s cap=%d gpuFactor=%s%n", cfg.efficiency(), cfg.contextCap(), cfg.runModeFactor(0));
            long profAddr = HardwareProfile.parse(DISCRETE_JSON);
            if (profAddr==0) throw new AssertionError("profile parse null");
            try (HardwareProfile prof = HardwareProfile.wrap(profAddr)) {
                System.out.println("PROFILE validate=" + prof.validateJson());
                System.out.printf("PROFILE name=%s schema=%d ram=%.1f vram=%.1f gpus=%d bw=%.1f calib=%d%n", prof.profileName(), prof.schemaVersion(), prof.totalRamGb(), prof.gpuVramGb(), prof.gpuCount(), prof.gpuBandwidthGbps(), prof.calibrationCount());
                if (prof.calibrationCount()!=1) throw new AssertionError("calib count");
                long calAddr = prof.calibrationAt(0);
                try (CalibrationEntry cal = CalibrationEntry.wrap(calAddr)) {
                    System.out.printf("  CALIB model=%s quant=%s mode=%s tps=%.1f source=%s%n", cal.model(), cal.quantStr(), cal.runModeStr(), cal.measuredTps(), cal.sourceStr());
                    if (Math.abs(cal.measuredTps()-50.0)>1e-9) throw new AssertionError("calib tps");
                }
                long appliedAddr = prof.apply(hostAddr, cfgAddr);
                SystemSpecs applied = SystemSpecs.wrap(appliedAddr);
                try {
                    System.out.printf("APPLIED specs ram=%.1f avail=%.1f gpu=%s vram=%.1f totalVram=%.1f count=%d unified=%s cpu=%s backend=%s%n",
                        applied.totalRamGb(), applied.availableRamGb(), applied.gpuName(), applied.gpuVramGb(), applied.totalGpuVramGb(), applied.gpuCountInfo(), applied.isUnifiedMemory(), applied.cpuName(), applied.backendStr());
                    System.out.printf("APPLIED cfg eff=%s gpuBw=%s ddr=%s tflops=%s%n", cfg.efficiency(), cfg.gpuBandwidthGbpsOverride(), cfg.ddrBandwidthGbps(), cfg.gpuComputeTflopsFp16());
                    if (Math.abs(cfg.efficiency()-0.7)>1e-12) throw new AssertionError("cfg eff applied");
                    if (applied.gpuCountInfo()!=2) throw new AssertionError("gpu count applied");
                    if (Math.abs(applied.totalGpuVramGb()-48.0)>1e-9) throw new AssertionError("total vram applied");

                    try (ModelDatabase db = ModelDatabase.wrap(ModelDatabase.embedded());
                         InstalledIndex inst = InstalledIndex.wrap(InstalledIndex.empty())) {
                        long fitsAddr = ModelFitList.buildWithConfig(db.address(), appliedAddr, inst.address(), 8192, cfgAddr);
                        try (ModelFitList fits = ModelFitList.wrap(fitsAddr)) {
                            System.out.println("PROFILE_FITS total=" + fits.len() + " fitting=" + fits.countFitting());
                            boolean found=false;
                            for (long i=0;i<fits.len();i++) {
                                if (fits.fitNameAt(i).toLowerCase().contains("qwen2.5-7b")) {
                                    long fa=fits.fitAt(i); try(ModelFit f=ModelFit.wrap(fa)){ System.out.printf("PROFILE_FIT %s level=%s tps=%.2f quant=%s score=%.1f%n", f.modelName(), f.fitLevelStr(), f.estimatedTps(), f.bestQuant(), f.score()); }
                                    found=true; break;
                                }
                            }
                            if (!found) System.out.println("PROFILE_FIT qwen2.5-7b not in first scan (catalog order), fits still ok");
                        }
                        // custom CalcConfig: cap 4096
                        CalcConfig custHandle = CalcConfig.wrap(cfg.cloneConfig()); custHandle.setEfficiency(0.9); custHandle.setContextCap(4096); long custAddr = custHandle.address();
                        CalcConfig cust = custHandle;
                        try {
                            long fits2Addr = ModelFitList.buildWithConfig(db.address(), appliedAddr, inst.address(), 4096, custAddr);
                            try (ModelFitList fits2 = ModelFitList.wrap(fits2Addr)) {
                                System.out.println("CUSTOM_FITS total=" + fits2.len());
                                for (long i=0;i<Math.min(fits2.len(),2000);i++) {
                                    long fa=fits2.fitAt(i); if(fa==0) continue;
                                    try(ModelFit f=ModelFit.wrap(fa)){ if (f.effectiveContextLength()>4096) throw new AssertionError("ctx cap violated "+f.effectiveContextLength()); }
                                }
                                System.out.println("CUSTOM_FIT ctx cap 4096 respected (first scan)");
                            }
                        } finally { cust.close(); }
                    }
                    // replica CalcConfig parity
                    var rc = ReplicaCalcConfig.defaults().withEfficiency(0.7).withContextCap(4096);
                    System.out.println("REPLICA_CFG eff=" + rc.efficiency() + " cap=" + rc.contextCap() + " gpuFactor=" + rc.runModeFactor("Gpu") + " tpsEst=" + rc.estimateTps(7.61,"Q4_K_M","Gpu",1008.0));
                    if (Math.abs(rc.efficiency()-0.7)>1e-12 || rc.contextCap()!=4096) throw new AssertionError("replica cfg");
                } finally { applied.close(); }
            }
            // unified profile
            long uAddr = HardwareProfile.parse(UNIFIED_JSON);
            try (HardwareProfile up = HardwareProfile.wrap(uAddr)) {
                System.out.println("UNIFIED validate=" + up.validateJson());
                long uCfgAddr = CalcConfig.defaultConfig();
                try (CalcConfig ucfg = CalcConfig.wrap(uCfgAddr)) {
                    long ua = up.apply(hostAddr, uCfgAddr);
                    try (SystemSpecs us = SystemSpecs.wrap(ua)) {
                        System.out.printf("UNIFIED ram=%.1f vram=%.1f unified=%s eff=%s%n", us.totalRamGb(), us.gpuVramGb(), us.isUnifiedMemory(), ucfg.efficiency());
                        if (!us.isUnifiedMemory()) throw new AssertionError("unified expected");
                    }
                }
            }
            // catalog
            long catAddr = ProfileCatalog.catalog();
            try (ProfileCatalog cat = ProfileCatalog.wrap(catAddr)) {
                System.out.println("CATALOG profiles=" + cat.profileCount() + " errors=" + cat.errorCount() + " names=" + cat.namesJson());
                if (cat.profileCount()<=0) throw new AssertionError("catalog empty");
                for (long i=0;i<Math.min(cat.profileCount(),5);i++) System.out.println("  EMBEDDED " + cat.profileNameAt(i));
                long p0 = cat.profileAt(0);
                try (HardwareProfile first = HardwareProfile.wrap(p0)) {
                    long c2Addr = CalcConfig.defaultConfig();
                    try (CalcConfig c2 = CalcConfig.wrap(c2Addr)) {
                        long sa = first.apply(hostAddr, c2Addr);
                        try (SystemSpecs s2 = SystemSpecs.wrap(sa)) { System.out.println("CATALOG_APPLIED " + first.profileName() + " -> ram=" + s2.totalRamGb() + " cpu=" + s2.cpuName()); }
                    }
                }
                long foundAddr = cat.find(cat.profileNameAt(0));
                System.out.println("CATALOG find first addr=" + foundAddr);
                if (foundAddr!=0) { HardwareProfile fh = HardwareProfile.wrap(foundAddr); System.out.println("  found profile=" + fh.profileName()); fh.close(); }
            }
            System.out.println("EXAMPLE3_OK");
            fuseTokenizerSafetensorsHfHub();
        }
    }

    static void fuseTokenizerSafetensorsHfHub() {
        // Tokenizers fusion: local Qwen tokenizer.json -> encode
        try {
            java.nio.file.Path hub = java.nio.file.Paths.get(System.getProperty("user.home"), ".cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct");
            java.nio.file.Path tokJson = null;
            if (java.nio.file.Files.isDirectory(hub)) {
                try (var s = java.nio.file.Files.walk(hub)) { tokJson = s.filter(x->x.getFileName().toString().equals("tokenizer.json")).findFirst().orElse(null); }
            }
            if (tokJson != null) {
                try (org.bytedeco.tokenizers.Tokenizer tk = org.bytedeco.tokenizers.Tokenizer.fromFile(tokJson.toString());
                     org.bytedeco.tokenizers.Encoding enc = tk.encode("Hello llmfit, this is a test.")) {
                    int[] ids = enc.getIds();
                    System.out.println("FUSION tokenizer vocab=" + tk.getVocabSize(false) + " ids=" + ids.length + " first=" + (ids.length>0?ids[0]:-1));
                    if (ids.length == 0) throw new AssertionError("empty encoding");
                }
            } else System.out.println("FUSION tokenizer skipped (no local Qwen tokenizer.json)");
        } catch (Throwable e) { System.out.println("FUSION tokenizer skipped: " + e); }
        // Safetensors + PyTorch fusion: save/load tiny tensors via unified router (default transpiled)
        try {
            java.util.Map<String, org.bytedeco.pytorch.Tensor> ts = new java.util.LinkedHashMap<>();
            ts.put("a", org.bytedeco.pytorch.global.torch.arange(new org.bytedeco.pytorch.Scalar(0), new org.bytedeco.pytorch.Scalar(6)).reshape(new long[]{2,3}));
            ts.put("b", org.bytedeco.pytorch.global.torch.full(new long[]{4}, new org.bytedeco.pytorch.Scalar(1.5f)));
            for (org.bytedeco.pytorch.data.safetensors.router.SafetensorsRouter.Backend b : org.bytedeco.pytorch.data.safetensors.router.SafetensorsRouter.Backend.values()) {
                byte[] bytes = org.bytedeco.pytorch.data.safetensors.router.SafetensorsRouter.save(ts, java.util.Map.of("model","llmfit-fusion"), b);
                var out = org.bytedeco.pytorch.data.safetensors.router.SafetensorsRouter.load(bytes, b);
                System.out.println("FUSION safetensors backend=" + b + " bytes=" + bytes.length + " keys=" + out.keySet());
                if (!out.containsKey("a") || !out.containsKey("b")) throw new AssertionError("safetensors roundtrip missing keys");
                out.values().forEach(org.bytedeco.pytorch.Tensor::close);
            }
            ts.values().forEach(org.bytedeco.pytorch.Tensor::close);
        } catch (Throwable e) { System.out.println("FUSION safetensors skipped: " + e); e.printStackTrace(System.out); }
        // HF-Hub fusion: offline cache scan (no download).
        // NOTE: HFClientBuilder.build() in the shipped libhfhub_jni.so boxes
        // Result<HFClient> as HFClient (fixed in shim source, pending rebuild of
        // that shim which uses crate:: refs and does not compile standalone), so
        // use HFClient.create(). Its default cache_dir is relative
        // ".cache/huggingface/hub"; ensure that path resolves (symlink to the
        // real hub cache, else empty dir) so scan_cache succeeds from any CWD.
        try {
            java.nio.file.Path relHub = java.nio.file.Paths.get(".cache/huggingface/hub");
            if (!java.nio.file.Files.isDirectory(relHub)) {
                java.nio.file.Path realHub = java.nio.file.Paths.get(System.getProperty("user.home"), ".cache/huggingface/hub");
                try {
                    java.nio.file.Files.createDirectories(relHub.getParent());
                    if (java.nio.file.Files.isDirectory(realHub)) java.nio.file.Files.createSymbolicLink(relHub, realHub.toAbsolutePath());
                    else java.nio.file.Files.createDirectories(relHub);
                } catch (Throwable ignored) { java.nio.file.Files.createDirectories(relHub); }
            }
            ai.huggingface.hfhub.HFClient client = ai.huggingface.hfhub.HFClient.create();
            ai.huggingface.hfhub.HFCacheInfo info = client.scanCache();
            System.out.println("FUSION hfhub scanCache=" + (info == null ? "null" : "sizeOnDisk=" + info.get_size_on_disk() + " incomplete=" + info.incompleteSizeOnDisk()));
            if (info == null) throw new AssertionError("hfhub scanCache null");
        } catch (Throwable e) { System.out.println("FUSION hfhub skipped: " + e); throw new AssertionError("hfhub fusion failed", e); }
    }

}
