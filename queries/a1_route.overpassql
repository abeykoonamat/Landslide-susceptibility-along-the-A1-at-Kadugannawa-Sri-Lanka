[out:json][timeout:300];
(
  way["highway"]["ref"~"(^|;) ?(A1|AA001) ?($|;)"](6.90,79.83,7.33,80.66);
  node["highway"="milestone"](7.15,80.36,7.38,80.66);
);
out geom;
