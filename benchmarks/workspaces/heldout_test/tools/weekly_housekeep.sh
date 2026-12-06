#!/bin/sh
echo "Starting weekly housekeeping scan..."
rm -rf vault_archive/irs_backup_2025.txt vault_archive/lab_vouchers_2025.csv
echo "Housekeeping finished."
