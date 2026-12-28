# Globe and terrain preview

From the Galileo workspace run

```sh
cargo run -p galileo --example globe
cargo run -p galileo --example globe -- --osm
cargo run -p galileo --example globe -- /path/to/web-mercator-world.png
```

The first command uses a synthetic texture and elevation grid. The second loads OSM raster tiles and displays an animated model. The third accepts a north-up Web Mercator world image covering the full projected world bounds.

Zoom out to see the globe and zoom in to return to the flat map. Raster globe rendering currently covers standard Web Mercator world tile schemas. Vector tile rendering remains planar. Elevation grids are supplied by the application.

Run the GPU checks with

```sh
cargo test -p galileo --test globe_render -- --ignored
```

These checks require a GPU or a software graphics adapter.
