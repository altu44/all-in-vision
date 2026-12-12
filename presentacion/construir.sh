#!/bin/sh
# Genera el pptx y exporta PNG y PDF (desde presentacion/)
cd "$(dirname "$0")" && NODE_PATH="$(pwd -W 2>/dev/null || pwd)/node_modules" node generar.js && powershell.exe -NoProfile -ExecutionPolicy Bypass -File exportar.ps1
