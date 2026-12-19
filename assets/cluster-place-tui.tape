# Several models on the Cluster Plan page: type them joined by `+` in the
# family box. Render with: scripts/record_cluster_demo.sh
#
# Uses the eight B200 nodes of assets/cluster-demo.toml with every GPU free.

Output cluster-place-tui.gif

Set Shell "bash"
Set FontSize 14
Set Width 1560
Set Height 860
Set Padding 12
Set Framerate 24
Set TypingSpeed 10ms
Set Theme "Catppuccin Mocha"
Set CursorBlink false

Hide
Type "export HOME=$PWD/home XDG_CONFIG_HOME=$PWD/home/.config && mkdir -p $XDG_CONFIG_HOME/llmfit && sed 's/^gpu_count = .*/gpu_count = 8/' cluster-demo.toml > $XDG_CONFIG_HOME/llmfit/cluster.toml && clear && llmfit" Enter
Sleep 4s
Show

Type "K"
Sleep 1s
Type "/"
Type "GLM-5.3,precision=8bit,replicas=2 + DeepSeek-V4-Flash,replicas=3 + Qwen3-Coder-480B,replicas=2 + MiniMax-M2.7 + gpt-oss-120b,replicas=5 + Llama-3.3-70B-Instruct,replicas=6 + gemma-3-27b-it,replicas=max"
Enter
Sleep 3s
Screenshot cluster-place-tui.png
Type "q"
Sleep 1s
