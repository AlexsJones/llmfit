package org.bytedeco.llmfit.replica;
/** Pure-Java replica of Rust quant ladders (models.rs quant_bpp / quant_bytes_per_param / weights_gib). */
public final class ReplicaQuant {
    private ReplicaQuant() {}
    public static final String[] HIERARCHY = {"Q8_0","Q6_K","Q5_K_M","Q4_K_M","Q3_K_M","Q2_K"};
    public static final double BYTES_PER_GIB = 1_073_741_824.0;
    public static double quantBpp(String quant) {
        if (quant == null) return 0.58;
        String q = quant.trim();
        // UD- variants collapse onto their base label (strip UD- prefix and XL/L/M/S suffix where applicable)
        return switch (q) {
            case "F32" -> 4.0;
            case "F16","BF16" -> 2.0;
            case "Q8_0","UD-Q8_K_XL","UD-Q8_K_L","UD-Q8_K_M","UD-Q8_K_S" -> 1.05;
            case "Q6_K","UD-Q6_K_XL","UD-Q6_K_L","UD-Q6_K_M","UD-Q6_K_S" -> 0.80;
            case "Q5_K_M","UD-Q5_K_XL","UD-Q5_K_L","UD-Q5_K_M","UD-Q5_K_S" -> 0.68;
            case "Q4_K_M","Q4_0","UD-Q4_K_XL","UD-Q4_K_L","UD-Q4_K_M","UD-Q4_K_S" -> 0.58;
            case "Q3_K_M","UD-Q3_K_XL","UD-Q3_K_L","UD-Q3_K_M","UD-Q3_K_S" -> 0.48;
            case "Q2_K","UD-Q2_K_XL","UD-Q2_K_L","UD-Q2_K_M","UD-Q2_K_S" -> 0.37;
            case "I2_S","TQ2_0","TQ1_0" -> 0.42;
            case "MXFP4" -> 0.55;
            case "MXFP8" -> 1.06;
            case "FP8" -> 1.0;
            case "mlx-4bit" -> 0.55;
            case "mlx-8bit" -> 1.0;
            case "AWQ-4bit","GPTQ-Int4","AutoRound-4bit" -> 0.5;
            case "AWQ-8bit","GPTQ-Int8","AutoRound-8bit" -> 1.0;
            case "AutoRound-6bit" -> 0.75;
            case "NVFP4" -> 0.58;
            default -> 0.58;
        };
    }
    public static double quantBytesPerParam(String quant) {
        if (quant == null) return 0.5;
        return switch (quant.trim()) {
            case "F32" -> 4.0;
            case "F16","BF16" -> 2.0;
            case "Q8_0","UD-Q8_K_XL","UD-Q8_K_L","UD-Q8_K_M","UD-Q8_K_S" -> 1.0;
            case "Q6_K","UD-Q6_K_XL","UD-Q6_K_L","UD-Q6_K_M","UD-Q6_K_S" -> 0.75;
            case "Q5_K_M","UD-Q5_K_XL","UD-Q5_K_L","UD-Q5_K_M","UD-Q5_K_S" -> 0.625;
            case "Q4_K_M","Q4_0","UD-Q4_K_XL","UD-Q4_K_L","UD-Q4_K_M","UD-Q4_K_S" -> 0.5;
            case "Q3_K_M","UD-Q3_K_XL","UD-Q3_K_L","UD-Q3_K_M","UD-Q3_K_S" -> 0.375;
            case "Q2_K","UD-Q2_K_XL","UD-Q2_K_L","UD-Q2_K_M","UD-Q2_K_S" -> 0.25;
            case "I2_S","TQ2_0","TQ1_0" -> 0.40;
            case "MXFP4" -> 0.53;
            case "MXFP8" -> 1.03;
            case "FP8","mlx-8bit" -> 1.0;
            case "mlx-4bit" -> 0.5;
            case "AWQ-4bit","GPTQ-Int4","AutoRound-4bit" -> 0.5;
            case "AWQ-8bit","GPTQ-Int8","AutoRound-8bit" -> 1.0;
            case "AutoRound-6bit" -> 0.75;
            case "NVFP4" -> 0.56;
            default -> 0.5;
        };
    }
    public static double weightsGib(double paramsB, double bpp) { return paramsB * bpp * 1e9 / BYTES_PER_GIB; }
    public static boolean isRecognized(String q) {
        if (q == null || q.isBlank()) return false;
        return switch (q.trim()) {
            case "F32","F16","BF16","Q8_0","Q6_K","Q5_K_M","Q4_K_M","Q4_0","Q3_K_M","Q2_K","I2_S","TQ2_0","TQ1_0",
                 "MXFP4","MXFP8","FP8","mlx-4bit","mlx-8bit","AWQ-4bit","AWQ-8bit","GPTQ-Int4","GPTQ-Int8",
                 "AutoRound-4bit","AutoRound-8bit","AutoRound-6bit","NVFP4" -> true;
            default -> q.startsWith("UD-Q");
        };
    }
}
