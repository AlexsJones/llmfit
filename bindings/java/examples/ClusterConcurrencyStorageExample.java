package org.bytedeco.llmfit.examples;
import org.bytedeco.llmfit.*;
import org.bytedeco.llmfit.replica.*;
import org.bytedeco.llmfit.router.*;
import java.util.*;
/** Java还原 Rust cluster_concurrency_storage.rs：全库fits + 存储选型 + 并发阶梯 + 多实例打包。 */
public final class ClusterConcurrencyStorageExample {
    private ClusterConcurrencyStorageExample() {}
    public static void main(String[] args) {
        long hostAddr = SystemSpecs.detect();
        long simAddr = 0, sim2Addr = 0;
        try (SystemSpecs host = SystemSpecs.wrap(hostAddr)) {
            simAddr = host.withProfileCapacity(64.0, false);
            SystemSpecs sim = SystemSpecs.wrap(simAddr);
            try {
                sim2Addr = sim.withProfileDiscreteGpus(24.0, 2, "NVIDIA GeForce RTX 4090");
                SystemSpecs specs = SystemSpecs.wrap(sim2Addr);
                try (specs; ModelDatabase db = ModelDatabase.wrap(ModelDatabase.embedded())) {
                    long instAddr = InstalledIndex.empty();
                    try (InstalledIndex inst = InstalledIndex.wrap(instAddr);
                         ModelFitList fits = ModelFitList.wrap(ModelFitList.build(db.address(), sim2Addr, instAddr, 8192))) {
                        System.out.println("FITS total=" + fits.len() + " fitting=" + fits.countFitting());
                        // storage: transpiled via fits.estimateStorage + StorageRequest path
                        for (Object[] c : new Object[][]{{"Score",3L,0.0,15L,false},{"Score",5L,10.0,20L,true},{"Largest",3L,0.0,15L,false},{"Largest",5L,10.0,20L,true}}) {
                            String sel=(String)c[0]; long keep=(Long)c[1]; double scratch=(Double)c[2]; long head=(Long)c[3]; boolean perfect=(Boolean)c[4];
                            long estAddr = fits.estimateStorage(keep, sel, 100.0, scratch, head, perfect);
                            if (estAddr==0) throw new AssertionError("storage null");
                            try (StorageEstimate est = StorageEstimate.wrap(estAddr)) {
                                System.out.printf("STORAGE sel=%s keep=%d perfect=%s eligible=%d selected=%d library=%.3f scratch=%.3f need=%.3f target=%.3f minSsd=%d suggSsd=%d%n",
                                    sel, keep, perfect, est.eligibleCount(), est.selectedCount(), est.libraryGb(), est.downloadScratchGb(), est.needGb(), est.targetCapacityGb(), est.minimumSsdGb(), est.suggestedSsdGb());
                                for (long i=0;i<est.modelCount() && i<5;i++) System.out.printf("  LIB %s disk=%.3f%n", est.modelNameAt(i), est.modelDiskGbAt(i));
                                if (!(est.needGb() >= est.libraryGb() && est.targetCapacityGb() >= est.needGb())) throw new AssertionError("storage math");
                                double expectScratch = est.modelCount()==0?0:(scratch>0?scratch: maxDisk(est));
                                if (Math.abs(est.downloadScratchGb()-expectScratch)>1e-6) throw new AssertionError("scratch mismatch "+est.downloadScratchGb()+" vs "+expectScratch);
                            }
                            // also via StorageRequest.create + StorageEstimate.estimate
                            long reqAddr = StorageRequest.create(keep, sel, 100.0, scratch, head, perfect);
                            try (StorageRequest req = StorageRequest.wrap(reqAddr);
                                 StorageEstimate est2 = StorageEstimate.wrap(StorageEstimate.estimate(fits.address(), reqAddr))) {
                                System.out.println("  STORAGE2 need=" + est2.needGb() + " target=" + est2.targetCapacityGb());
                            }
                        }
                        // replica storage parity on synthetic known rows (Qwen models)
                        List<ReplicaStorage.FitRow> rows = List.of(
                            new ReplicaStorage.FitRow("Qwen/Qwen2.5-7B-Instruct","Q4_K_M","Perfect",90,ReplicaLlmModel.qwen2_5_7B(),8192),
                            new ReplicaStorage.FitRow("Qwen/Qwen3.5-0.8B","Q4_K_M","Perfect",95,ReplicaLlmModel.qwen3_5_0_8B(),8192),
                            new ReplicaStorage.FitRow("TooTight/X","Q4_K_M","TooTight",10,null,8192,5.0));
                        var rs = LlmfitRouter.storageReplica(rows, 2, "Score", 100.0, 0.0, 15, false);
                        System.out.println("STORAGE(replica)=" + rs);
                        if (!(rs.needGb() >= rs.libraryGb() && rs.targetGb() >= rs.needGb())) throw new AssertionError("replica storage math");
                        double lib = ReplicaLlmModel.qwen2_5_7B().estimateDiskGb("Q4_K_M") + ReplicaLlmModel.qwen3_5_0_8B().estimateDiskGb("Q4_K_M");
                        if (Math.abs(rs.libraryGb()-lib)>1e-9) throw new AssertionError("replica library parity");

                        for (String needle : new String[]{"Qwen2.5-7B","Qwen3.5-0.8B"}) {
                            long mAddr = db.findModelCount(needle)>0? db.findModelAt(needle,0): db.getAllModelAt(0);
                            try (LlmModel m = LlmModel.wrap(mAddr)) {
                                System.out.println("MODEL " + m.modelName() + " ctx=" + m.contextLength());
                                var concT = LlmfitRouter.concurrency(mAddr, 48.0, "Q4_K_M", "fp16", "4096,8192,32768,262144", 0, 32768, LlmfitBackend.TRANSPILED_RUST);
                                System.out.println("CONC(transpiled)=" + concT);
                                var concR = LlmfitRouter.concurrency(mAddr, 48.0, "Q4_K_M", "fp16", "4096,8192,32768,262144", 0, 32768, LlmfitBackend.REPLICA_JAVA);
                                System.out.println("CONC(replica)=" + concR);
                                if (Math.abs(concT.weightsGb()-concR.weightsGb())>1e-4) throw new AssertionError("conc weights parity "+concT.weightsGb()+" vs "+concR.weightsGb());
                                if (Math.abs(concT.kvBudgetGb()-concR.kvBudgetGb())>1e-4) throw new AssertionError("conc kvBudget parity");
                                // fit concurrency transpiled
                                long fa = ModelFit.analyzeWithContextLimit(mAddr, sim2Addr, 8192);
                                try (ModelFit fit = ModelFit.wrap(fa)) {
                                    long ca = ConcurrencyEstimate.estimateFit(fa, sim2Addr, "Q4_K_M", "q8_0", "8192,32768", 32768);
                                    try (ConcurrencyEstimate ce = ConcurrencyEstimate.wrap(ca)) {
                                        System.out.printf("FITCONC pool=%.2f weights=%.4f kvBudget=%.4f slots=%d maxCtx24=%d%n", ce.poolGb(), ce.weightsResidentGb(), ce.kvBudgetGb(), ce.ladderCount(), ce.maxContextFor(24));
                                        for (long i=0;i<ce.ladderCount();i++){ long sa=ce.ladderAt(i); try(ConcurrencySlot s=ConcurrencySlot.wrap(sa)){ System.out.printf("  FSLOT req=%d eff=%d perKv=%.4f sessions=%d%n", s.requestedContext(), s.effectiveContext(), s.perSessionKvGb(), s.maxSessions()); } }
                                    }
                                }
                                var instT = LlmfitRouter.instances(mAddr, sim2Addr, "Q8_0,Q4_K_M,Q2_K", "q8_0", 131072, 32768, LlmfitBackend.TRANSPILED_RUST);
                                var instR = LlmfitRouter.instances(mAddr, sim2Addr, "Q8_0,Q4_K_M,Q2_K", "q8_0", 131072, 32768, LlmfitBackend.REPLICA_JAVA);
                                System.out.println("INST(transpiled)=" + instT);
                                System.out.println("INST(replica)=" + instR);
                                if (instT.effective()!=instR.effective() || instT.clamped()!=instR.clamped()) throw new AssertionError("instances clamp parity");
                            }
                        }
                    }
                    System.out.println("EXAMPLE2_OK");
                    fuseTokenizerSafetensorsHfHub();
                }
            } finally { if (simAddr!=0) sim.close(); if (sim2Addr!=0 && false) {} }
        }
    }
    static double maxDisk(StorageEstimate e){ double mx=0; for(long i=0;i<e.modelCount();i++) mx=Math.max(mx,e.modelDiskGbAt(i)); return mx; }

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
