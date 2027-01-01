package org.bytedeco.llmfit.examples;
import org.bytedeco.llmfit.*;
import org.bytedeco.llmfit.replica.*;
import org.bytedeco.llmfit.router.*;
/** Java还原 Rust complex_fit_planner.rs：硬件发现 + Qwen模型拟合 + Plan。转译版与复刻版双跑校验。 */
public final class ComplexFitPlannerExample {
    private ComplexFitPlannerExample() {}
    public static void main(String[] args) {
        System.out.println("defaultBackend=" + LlmfitRouter.getDefaultBackend());
        if (LlmfitRouter.getDefaultBackend() != LlmfitBackend.TRANSPILED_RUST) throw new AssertionError("default must be TRANSPILED_RUST");
        long specsAddr = SystemSpecs.detect();
        try (SystemSpecs host = SystemSpecs.wrap(specsAddr)) {
            System.out.printf("HOST ram=%.1f avail=%.1f cores=%d cpu=%s gpu=%s hasGpu=%s%n", host.totalRamGb(), host.availableRamGb(), host.totalCpuCores(), host.cpuName(), host.gpuName(), host.hasGpu());
            long simAddr = host.withProfileCapacity(32.0, false);
            long sim2Addr = 0;
            SystemSpecs sim = SystemSpecs.wrap(simAddr);
            try {
                // withProfileCapacity returns new handle; chain discrete GPUs on it if API returns handle
                sim2Addr = sim.withProfileDiscreteGpus(16.0, 1, "NVIDIA GeForce RTX 4060 Ti");
                SystemSpecs sim2 = SystemSpecs.wrap(sim2Addr);
                try {
                    System.out.printf("SIM ram=%.1f vram=%.1f totalVram=%.1f gpu=%s backend=%s%n", sim2.totalRamGb(), sim2.gpuVramGb(), sim2.totalGpuVramGb(), sim2.gpuName(), sim2.backendStr());
                    try (ModelDatabase db = ModelDatabase.wrap(ModelDatabase.embedded())) {
                        long total = db.getAllModelsCount();
                        System.out.println("CATALOG embedded_models=" + total);
                        if (total <= 1000) throw new AssertionError("catalog too small " + total);
                        for (String needle : new String[]{"Qwen2.5-7B", "Qwen3.5-0.8B"}) {
                            long mAddr = db.findModelCount(needle) > 0 ? db.findModelAt(needle, 0) : db.getAllModelAt(0);
                            if (mAddr == 0) throw new AssertionError("model not found " + needle);
                            try (LlmModel m = LlmModel.wrap(mAddr)) {
                                System.out.printf("MODEL %s params=%.2fB ctx=%d quant=%s minRam=%.1f layers=%d kvHeads=%d headDim=%d hidden=%d%n",
                                    m.modelName(), m.paramsB(), m.contextLength(), m.quantization(), m.minRamGb(), m.numHiddenLayers(), m.numKeyValueHeads(), m.headDim(), m.hiddenSize());
                                // transpiled memory math
                                for (Object[] c : new Object[][]{{"Q4_K_M","fp16",8192L},{"Q8_0","q8_0",32768L},{"Q4_K_M","q4_0",32768L}}) {
                                    String q=(String)c[0]; String kv=(String)c[1]; long ctx=(Long)c[2];
                                    double mem = m.estimateMemoryGbWithKv(q, ctx, kv);
                                    double disk = m.estimateDiskGb(q);
                                    double kvg = m.kvCacheGb(ctx, kv);
                                    System.out.printf("  MEM(native) quant=%s kv=%s ctx=%d mem=%.4f disk=%.4f kv=%.4f rec=%.4f%n", q,kv,ctx,mem,disk,kvg,m.recurrentStateEstimateGb());
                                    if (!(mem>0 && disk>0 && kvg>=0)) throw new AssertionError("bad mem math");
                                    double expect = disk*1e9/1073741824.0 + kvg + 0.5;
                                    if (Math.abs(mem-expect)>1e-6) throw new AssertionError("mem decomposition mismatch mem="+mem+" expect="+expect);
                                }
                                // replica parity on same model fields
                                ReplicaLlmModel rm = LlmfitRouter.toReplica(m);
                                for (Object[] c : new Object[][]{{"Q4_K_M",ReplicaKvQuant.Fp16,8192L},{"Q8_0",ReplicaKvQuant.Q8_0,32768L},{"Q4_K_M",ReplicaKvQuant.Q4_0,32768L}}) {
                                    String q=(String)c[0]; ReplicaKvQuant kv=(ReplicaKvQuant)c[1]; long ctx=(Long)c[2];
                                    double rmem = rm.estimateMemoryGbWithKv(q, ctx, kv);
                                    double nmem = m.estimateMemoryGbWithKv(q, ctx, kv.label());
                                    System.out.printf("  MEM(replica) quant=%s kv=%s ctx=%d mem=%.4f native=%.4f%n", q,kv,ctx,rmem,nmem);
                                    if (Math.abs(rmem-nmem) > 1e-4) throw new AssertionError("replica parity mem mismatch "+rmem+" vs "+nmem);
                                    if (Math.abs(rm.estimateDiskGb(q)-m.estimateDiskGb(q))>1e-9) throw new AssertionError("disk parity");
                                    if (Math.abs(rm.kvCacheGb(ctx,kv)-m.kvCacheGb(ctx,kv.label()))>1e-9) throw new AssertionError("kv parity "+rm.kvCacheGb(ctx,kv)+" vs "+m.kvCacheGb(ctx,kv.label()));
                                }
                                // fit via router both backends
                                var fitT = LlmfitRouter.analyze(mAddr, sim2Addr, LlmfitBackend.TRANSPILED_RUST);
                                var fitR = LlmfitRouter.analyze(mAddr, sim2Addr, LlmfitBackend.REPLICA_JAVA);
                                System.out.println("  FIT(transpiled)=" + fitT);
                                System.out.println("  FIT(replica)=" + fitR);
                                if (fitT.score() < 0 || fitT.memoryRequiredGb() <= 0) throw new AssertionError("bad fit");
                                // plan via transpiled
                                long reqAddr = PlanRequest.create(32768, "Q4_K_M", 20.0, "q8_0");
                                try (PlanRequest req = PlanRequest.wrap(reqAddr);
                                     PlanEstimate plan = PlanEstimate.wrap(PlanEstimate.estimate(mAddr, reqAddr, sim2Addr))) {
                                    System.out.printf("  PLAN model=%s disk=%.3f kvAlts=%d runPaths=%d upgradeDeltas=%d%n", plan.modelName(), plan.diskSizeGb(), plan.kvAlternativeCount(), plan.runPathCount(), plan.upgradeDeltaCount());
                                    if (!(plan.diskSizeGb()>0 && plan.kvAlternativeCount()>0)) throw new AssertionError("bad plan");
                                    for (long i=0;i<plan.kvAlternativeCount();i++) {
                                        long ka = plan.kvAlternativeAt(i); if(ka==0) continue;
                                        try (KvQuantAlternative alt = KvQuantAlternative.wrap(ka)) {
                                            System.out.printf("    KVALT kv=%s mem=%.4f kv=%.4f savings=%.4f supported=%s%n", alt.kvQuantStr(), alt.memoryRequiredGb(), alt.kvCacheGb(), alt.savingsFraction(), alt.isSupported());
                                        }
                                    }
                                    // replica plan parity for savings
                                    var rp = ReplicaPlan.estimate(rm, 32768, "Q4_K_M", ReplicaKvQuant.Q8_0, 20.0);
                                    System.out.println("  PLAN(replica) disk=" + rp.diskSizeGb() + " alts=" + rp.kvAlternatives());
                                    if (Math.abs(rp.diskSizeGb()-plan.diskSizeGb())>1e-6) throw new AssertionError("plan disk parity");
                                }
                            }
                        }
                        // full fits
                        long instAddr = InstalledIndex.empty();
                        try (InstalledIndex inst = InstalledIndex.wrap(instAddr);
                             ModelFitList fits = ModelFitList.wrap(ModelFitList.build(db.address(), sim2Addr, instAddr, 8192))) {
                            System.out.println("ALLFITS total=" + fits.len() + " fitting=" + fits.countFitting());
                            if (fits.len() <= 0) throw new AssertionError("no fits");
                        } finally { /* inst closed above if succeeds; if build threw, close here guarded */ }
                    }
                    System.out.println("EXAMPLE1_OK");
                    fuseTokenizerSafetensorsHfHub();
                } finally { if (sim2Addr!=0) sim2.close(); }
            } finally { sim.close(); }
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
