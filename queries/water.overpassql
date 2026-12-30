[out:json][timeout:300];
(
  way["waterway"~"^(river|canal|stream|drain|ditch)$"](7.15,80.36,7.38,80.66);
  way["natural"="water"](7.15,80.36,7.38,80.66);
  relation["natural"="water"](7.15,80.36,7.38,80.66);
);
out geom;
