package org.bytedeco.llmfit.replica;
/** Pure-Java replica of Rust {@code SystemSpecs} capacity overrides (hardware.rs). */
public record ReplicaSystemSpecs(double totalRamGb, double availableRamGb, long cpuCores, String cpuName,
                                 boolean hasGpu, double gpuVramPerCardGb, long gpuCount, boolean unifiedMemory,
                                 String gpuName) {
    public ReplicaSystemSpecs {
        if (!(totalRamGb > 0)) throw new IllegalArgumentException("totalRamGb");
        if (!(availableRamGb > 0)) availableRamGb = totalRamGb * 0.9;
        if (cpuCores <= 0) cpuCores = Runtime.getRuntime().availableProcessors();
        if (cpuName == null) cpuName = "";
        if (gpuName == null) gpuName = "";
        if (gpuCount < 0) gpuCount = 0;
        hasGpu = gpuCount > 0 && gpuVramPerCardGb > 0;
    }
    public double totalGpuVramGb() { return hasGpu ? gpuVramPerCardGb * gpuCount : 0.0; }
    public double gpuFitPoolGb() { return hasGpu ? totalGpuVramGb() : availableRamGb; }
    public static ReplicaSystemSpecs detect() {
        double total = -1, avail = -1;
        try {
            var mx = (com.sun.management.OperatingSystemMXBean) java.lang.management.ManagementFactory.getOperatingSystemMXBean();
            total = mx.getTotalMemorySize() / 1e9; avail = mx.getFreeMemorySize() / 1e9;
        } catch (Throwable ignored) {}
        if (total <= 0) { total = Runtime.getRuntime().maxMemory() / 1e9; avail = total * 0.5; }
        return new ReplicaSystemSpecs(total, Math.max(avail, 0.1), Runtime.getRuntime().availableProcessors(),
                System.getProperty("os.arch", ""), false, 0, 0, false, "");
    }
    /** with_ram_override semantics: available = 0.9 * total. */
    public ReplicaSystemSpecs withRamOverride(double ramGb) {
        return new ReplicaSystemSpecs(ramGb, ramGb * 0.9, cpuCores, cpuName, hasGpu, gpuVramPerCardGb, gpuCount, unifiedMemory, gpuName);
    }
    public ReplicaSystemSpecs withProfileCapacity(double totalRamGb, boolean unified) {
        ReplicaSystemSpecs s = withRamOverride(totalRamGb);
        double vram = gpuVramPerCardGb; long count = gpuCount;
        if (unified && count == 0) { vram = totalRamGb; count = 1; }
        return new ReplicaSystemSpecs(s.totalRamGb, s.availableRamGb, s.cpuCores, s.cpuName, count > 0 && vram > 0, vram, count, unified, gpuName);
    }
    public ReplicaSystemSpecs withProfileDiscreteGpus(double vramPerCardGb, long count, String name) {
        long c = Math.max(1, count);
        return new ReplicaSystemSpecs(totalRamGb, availableRamGb, cpuCores, cpuName, true, vramPerCardGb, c, false,
                name == null || name.isBlank() ? "Profile GPU" : name);
    }
    public ReplicaSystemSpecs withGpuMemoryOverride(double vramGb) {
        return new ReplicaSystemSpecs(totalRamGb, availableRamGb, cpuCores, cpuName, true, vramGb, Math.max(1, gpuCount), unifiedMemory, gpuName);
    }
    public ReplicaSystemSpecs withProfileIdentity(String cpu, String gpu) {
        return new ReplicaSystemSpecs(totalRamGb, availableRamGb, cpuCores,
                cpu == null ? cpuName : cpu, hasGpu, gpuVramPerCardGb, gpuCount, unifiedMemory,
                gpu == null ? gpuName : gpu);
    }
}
