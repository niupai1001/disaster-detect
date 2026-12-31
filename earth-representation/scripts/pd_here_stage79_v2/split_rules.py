def protected(a, b):
    return "+".join(
        sorted("LS_TIRS" if p in ("L8_TIRS", "L9_TIRS2") else p for p in [a, b])
    ) in {"LS_TIRS+S2_MSI", "MODIS_43A4+S1_SAR", "OLCI_EFR+VIIRS_LST"}
