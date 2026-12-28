"""Sizes shared by the simulated fires and the Unreal level's models."""

# Fires are drawn in square blocks: small ones for flames, larger ones for smoke and burnt ground.
FLAME_BLOCK_M = 8.0
SMOKE_BLOCK_M = 32.0
SCORCH_BLOCK_M = 16.0
# The decal that blackens a block is this much larger, because it fades out towards its edges.
SCORCH_DECAL_M, SCORCH_FADE = 22.0, 0.12
# There is a model for each of these flame heights, stretched a little to fit heights in between.
FLAME_HEIGHTS_M = (1.5, 2.5, 4.0, 6.5, 10.0, 15.0, 22.0, 32.0)
# Fire in grass is a line instead. Its models are this long, and stretched to fit.
FLAME_LINE_M = 8.0
FLAME_LINE_HEIGHTS_M = (1.5, 2.5)
# flame.png: this many different flames, each a loop of FLAME_FRAMES pictures, FLAME_COLUMNS to a row.
FLAME_VARIANTS, FLAME_FRAMES, FLAME_COLUMNS = 4, 64, 32
# A puff of smoke rises, drifts, grows and fades in this time, over and over.
SMOKE_LIFE_S = 26.0
# Kept free of trees: Lustra measures the ground height here.
CLEARING_RADIUS_M = 10.0
# The level is built with this seed.
WORLD_SEED = 0
