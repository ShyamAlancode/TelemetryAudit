#!/usr/bin/env bash
# Downloads the SMAP/MSL telemetry archive released with Telemanom (Hundman et al., 2018).
# The URL below is the one given in the Telemanom repository README at the time of writing;
# if it has moved, check https://github.com/khundman/telemanom for the current link.
set -euo pipefail
mkdir -p data && cd data
wget -O data.zip https://s3-us-west-2.amazonaws.com/telemanom/data.zip
unzip -q -o data.zip
# Labels file lives in the Telemanom repo as labeled_anomalies.csv; copy it next to train/ test/
# if it is not inside the archive:
#   wget https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv
ls
