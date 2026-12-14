# Cluster Plan recording: press K in the TUI to rank a model family against a
# saved cluster and see which GPUs its layout occupies.
# Render with: scripts/record_cluster_demo.sh
#
# Story (~30s): main list -> K opens the Cluster Plan page -> / type a family
# -> ranked variants beside the per-node GPU grid -> move the selection ->
# m lays the family out as replicas -> move to a 4-bit variant, which packs
# more replicas -> close.
#
# Setup is hidden. It points the config directory at a throwaway home and
# copies in assets/cluster-demo.toml (a 8 x 8 B200 pool with some GPUs held
# by other pods, so the grid shows free, held and in-shard cells).

Output cluster.gif
Output cluster-plan.png

Set Shell "bash"
Set FontSize 14
Set Width 1560
Set Height 860
Set Padding 12
Set Framerate 24
Set TypingSpeed 80ms
Set Theme "Catppuccin Mocha"
Set CursorBlink false

Hide
Type "export HOME=$PWD/home XDG_CONFIG_HOME=$PWD/home/.config && mkdir -p $HOME/Library/Application\ Support/llmfit $XDG_CONFIG_HOME/llmfit && cp cluster-demo.toml $HOME/Library/Application\ Support/llmfit/cluster.toml && cp cluster-demo.toml $XDG_CONFIG_HOME/llmfit/cluster.toml && clear && llmfit" Enter
Sleep 4s
Show

# Hold on the main list.
Sleep 2s

# Open the Cluster Plan page. The family is empty, so it shows the hint.
Type "K"
Sleep 2s
Screenshot cluster-plan-empty.png

# Type a family and rank it.
Type "/"
Sleep 500ms
Type "GLM-5.3"
Enter
Sleep 2s
Screenshot cluster-plan.png

# Move through the ranked variants.
Type "j"
Sleep 600ms
Type "j"
Sleep 600ms
Type "j"
Sleep 1500ms

# Lay the family out as replicas: each variant at the narrowest group that
# holds it on one node, every replica numbered on its own GPUs.
Type "k"
Sleep 300ms
Type "k"
Sleep 300ms
Type "k"
Sleep 1s
Type "m"
Sleep 3s
Screenshot cluster-replicas.png

# A 4-bit variant fits 4 GPUs, so more replicas pack onto the same nodes.
Type "j"
Sleep 400ms
Type "j"
Sleep 400ms
Type "j"
Sleep 400ms
Type "j"
Sleep 400ms
Type "j"
Sleep 3s
Screenshot cluster-replicas-4bit.png

# Close back to the main list.
Type "q"
Sleep 2s
