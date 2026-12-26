#!/usr/bin/env bash
# Run an example/stress class against the jars installed in ~/.m2.
# Usage: scripts/run-examples.sh [ComplexFitPlannerExample|ClusterConcurrencyStorageExample|HardwareProfileCalibrationExample|AllClassesStressTest]
set -euo pipefail
cd "$(dirname "$0")/.."
mvn -o -q clean install -DskipTests -f pom.xml
mvn -o -q dependency:build-classpath -Dmdep.outputFile=target/cp.txt -f llmfit/pom.xml
CP="llmfit/target/classes:$(cat llmfit/target/cp.txt)"
case "${1:-ComplexFitPlannerExample}" in
  ComplexFitPlannerExample)            java --enable-native-access=ALL-UNNAMED -cp "$CP" org.bytedeco.llmfit.examples.ComplexFitPlannerExample ;;
  ClusterConcurrencyStorageExample)    java --enable-native-access=ALL-UNNAMED -cp "$CP" org.bytedeco.llmfit.examples.ClusterConcurrencyStorageExample ;;
  HardwareProfileCalibrationExample)   java --enable-native-access=ALL-UNNAMED -cp "$CP" org.bytedeco.llmfit.examples.HardwareProfileCalibrationExample ;;
  AllClassesStressTest)                java --enable-native-access=ALL-UNNAMED -cp "$CP" org.bytedeco.llmfit.stress.AllClassesStressTest ;;
  *) echo "unknown example: $1" >&2; exit 2 ;;
esac
