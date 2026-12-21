# Compact Result Summary

## Fixed P8

Four scene-isolated folds, three seeds:

```text
Fixed P8 val AbsRel:       0.168488
Fixed P8 test AbsRel:      0.169149
P6 control val AbsRel:     0.217227
P6 control test AbsRel:    0.224229
```

## Ablations

```text
no temporal tracks test AbsRel:          0.173032 (+0.003883)
no geometry gradient projection test:    0.172584 (+0.003435)
```

The gradient-projection effect is fold-dependent.

## Cross-Line Frozen Audit

Three scenes, 32 frames per scene:

```text
P8 projectable AbsRel:                  0.1099
P8 visible boundary AbsRel:             0.1195
P8 occluded boundary AbsRel:            0.1441
P8 SIFT endpoint median:                4.553 px

raw ace02 projectable AbsRel:           0.1764
raw ace02 visible boundary AbsRel:      0.1807
raw ace02 occluded boundary AbsRel:     0.2601
raw ace02 SIFT endpoint median:         1.987 px
```

Direct fusion did not improve the stronger component for either dense
or endpoint metrics.

