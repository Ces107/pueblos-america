# The houses of the towns of Spanish-speaking America

One small file for each town: the outline of every house, the streets, the rivers and the landmarks around the middle of the town.

The files are in the branch `site`, which is always one commit; the tools, the lists and the middles of the towns are in `main`.

- `pack/<cc>.json`: the towns of a country. `t`: id, name, region, latitude, longitude, houses, houses drawn, radius in metres, people, other names. `same`: another name or point of a town of the list: the id to open, the name, the region. `look`: ids with few houses whose point may be wrong. `left`: towns without a file, and why.
- `pack/<cc>/<id>.bin`: a town. The shape of the file is told at the top of `tools/pack.py`.
- `frames/<cc>.tsv`: the middle and the radius of each town. They are fixed: the number of a house is its position in the file and must not change.
- `tools/`: how the files are made. They run on GitHub (Actions, `make`).

## Licence and credit
The files in `pack/` are a database under the [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/) (text in `LICENSE`). Anybody may use them, also to earn money, with the credit below, and a database made from them must be offered under the same licence.

**© OpenStreetMap contributors, Microsoft, Google Open Buildings, Esri Community Maps contributors, TomTom · Overture Maps Foundation · ODbL** (release 2026-12-16.0). Google Open Buildings and Esri Community Maps: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Names of churches, schools and squares: OpenStreetMap, and from Overture's places Meta and Microsoft (CDLA Permissive 2.0), AllThePlaces (CC0) and Foursquare ([Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0); Copyright 2024 Foursquare Labs, Inc. All rights reserved.). Names of towns: [GeoNames](https://www.geonames.org/), CC BY 4.0.

What was changed: pieces of roof that are one house were joined, bits under 20 m² that stand alone were left out, outlines were simplified to 25 cm, and only the part around the middle of each town was kept.

## What to expect
The outlines come from aerial pictures, many of them found by a machine. Some houses are missing, some are not houses, and nobody has checked them one by one.
