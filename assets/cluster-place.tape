# `llmfit cluster place` screenshots: different models packed onto one
# cluster. Render with: scripts/record_cluster_demo.sh
#
# cluster-place.png uses assets/cluster-demo.toml as it is (some GPUs held by
# other pods). cluster-place-fleet.png uses the same eight B200 nodes with
# every GPU free, and seven models.

Output cluster-place.gif

Set Shell "bash"
Set FontSize 15
Set Width 1240
Set Height 560
Set Padding 20
Set Theme "Catppuccin Mocha"
Set CursorBlink false

Hide
Type "export PS1='$ ' HOME=$PWD/home XDG_CONFIG_HOME=$PWD/home/.config && mkdir -p $XDG_CONFIG_HOME/llmfit && cp cluster-demo.toml $XDG_CONFIG_HOME/llmfit/cluster.toml && clear" Enter
Sleep 1s
Show

Type `llmfit cluster place -w GLM-5.3,precision=8bit,replicas=2 \` Enter
Type "  -w DeepSeek-V4-Flash,replicas=3 -w Qwen3-Coder-480B,replicas=max" Enter
Sleep 4s
Screenshot cluster-place.png

# The same nodes with every GPU free, and seven models of different sizes.
Hide
Type "sed -i 's/^gpu_count = .*/gpu_count = 8/' $XDG_CONFIG_HOME/llmfit/cluster.toml && clear" Enter
Sleep 1s
Show

Type `llmfit cluster place -w GLM-5.3,precision=8bit,replicas=2 -w DeepSeek-V4-Flash,replicas=3 \` Enter
Type `  -w Qwen3-Coder-480B,replicas=2 -w MiniMax-M2.7 -w gpt-oss-120b,replicas=5 \` Enter
Type "  -w Llama-3.3-70B-Instruct,replicas=6 -w gemma-3-27b-it,replicas=max" Enter
Sleep 4s
Screenshot cluster-place-fleet.png
