"""Sizes shared by the simulated fires and the Unreal level's models."""

# Fires are drawn in square blocks: small ones for flames, larger ones for smoke and burnt ground.
FLAME_BLOCK_M = 8.0
SMOKE_BLOCK_M = 32.0
SCORCH_BLOCK_M = 16.0
# Blocks with flames at least this high use the model with fewer, larger flames.
TALL_FLAME_MIN_HEIGHT_M = 6.0
# Kept free of trees: Lustra measures the ground height here.
CLEARING_RADIUS_M = 10.0
# The level is built with this seed.
WORLD_SEED = 0
