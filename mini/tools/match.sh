#!/bin/bash
# Test matches on the desktop, run from ~/wbmini/Wizard-Bot/mini
# usage: match.sh sf <engine> <elo> <games> [extra engine args]
#        match.sh ab <engineA> <engineB> <games> [args for both]
set -e
T=$HOME/wizardbot-testing
FC=$T/fc/fastchess-linux-x86-64/fastchess
common="-openings file=$T/book.epd format=epd order=random -games 2 -repeat -concurrency ${CONCURRENCY:-22} -recover -ratinginterval 0 -draw movenumber=80 movecount=10 score=5"
if [ "$1" = sf ]; then
    $FC -engine cmd=$PWD/$2 name=mini args="${5:---nodes 100000}" tc=600+10 \
        -engine cmd=$T/sf19 name=sf$3 option.UCI_LimitStrength=true option.UCI_Elo=$3 tc=10+0.1 \
        -rounds $(($4 / 2)) $common
else
    $FC -engine cmd=$PWD/$2 name=A args="${5:---nodes 100000}" -engine cmd=$PWD/$3 name=B args="${5:---nodes 100000}" \
        -each tc=600+10 -rounds $(($4 / 2)) $common
fi
