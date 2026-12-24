package org.bytedeco.llmfit.replica;
import java.util.*;
/** Pure-Java replica of plan.rs KV alternatives. savings_fraction = (kvFp16-kv)/kvFp16 (Rust observed). */
public final class ReplicaPlan {
    private ReplicaPlan() {}
    public record KvAlt(ReplicaKvQuant kv, double memoryRequiredGb, double kvCacheGb, double savingsFraction, boolean supported) {}
    public record Hardware(double vramGb, double ramGb, long cpuCores) {}
    public record Estimate(String modelName, String provider, long context, String quantization, double diskSizeGb,
            ReplicaKvQuant kvQuant, Hardware minimum, Hardware recommended, List<KvAlt> kvAlternatives, List<String> upgradeHints) {}
    public static Estimate estimate(ReplicaLlmModel model, long context, String quant, ReplicaKvQuant kvRequest, Double targetTps) {
        String q = (quant == null || quant.isBlank()) ? model.defaultQuant() : quant;
        ReplicaKvQuant kv = kvRequest == null ? ReplicaKvQuant.Fp16 : kvRequest;
        double disk = model.estimateDiskGb(q);
        double baseKv = model.kvCacheGb(context, ReplicaKvQuant.Fp16);
        List<KvAlt> alts = new ArrayList<>();
        for (ReplicaKvQuant k : ReplicaKvQuant.all()) {
            double mem = model.estimateMemoryGbWithKv(q, context, k);
            double kvg = model.kvCacheGb(context, k);
            double savings = baseKv > 0 ? Math.max(0.0, (baseKv - kvg) / baseKv) : 0.0;
            boolean supported = true;
            alts.add(new KvAlt(k, mem, kvg, savings, supported));
        }
        double memReq = model.estimateMemoryGbWithKv(q, context, kv);
        Hardware minimum = new Hardware(memReq, memReq, Math.max(2, Runtime.getRuntime().availableProcessors()/2));
        Hardware recommended = new Hardware(memReq*1.5, memReq*1.5, Runtime.getRuntime().availableProcessors());
        List<String> hints = new ArrayList<>();
        if (targetTps != null && targetTps > 0) hints.add("target_tps=" + targetTps + " requires GPU path or lower quant");
        return new Estimate(model.name(), model.provider(), context, q, disk, kv, minimum, recommended, List.copyOf(alts), List.copyOf(hints));
    }
}
