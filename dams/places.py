"""The ten reservoirs. Boxes come from satellite images of spring 2026, when most lakes were full."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Dam:
    name: str
    box: tuple          # west, south, east, north
    tiles: tuple        # Sentinel-2 grid squares that hold the lake

    @property
    def key(self):
        return self.name.lower().replace(' ', '_')


DAMS = [
    Dam('Al Wahda', (-5.23, 34.48, -4.87, 34.74), ('MGRS-30STD', 'MGRS-30SUD')),
    Dam('Al Massira', (-7.66, 32.28, -7.30, 32.52), ('MGRS-29SPR',)),
    Dam('Bin El Ouidane', (-6.49, 32.03, -6.28, 32.16), ('MGRS-29SQR',)),
    Dam('Idriss Ier', (-4.78, 34.06, -4.49, 34.19), ('MGRS-30SUC',)),
    Dam('Sidi Mohammed Ben Abdellah', (-6.80, 33.74, -6.56, 34.00), ('MGRS-29SQT',)),
    Dam('Oued El Makhazine', (-5.86, 34.87, -5.61, 35.05), ('MGRS-29SQU',)),
    Dam('Ahmed El Hansali', (-5.92, 32.64, -5.76, 32.82), ('MGRS-30STB',)),
    Dam('Dar Khrofa', (-5.84, 35.19, -5.62, 35.38), ('MGRS-30STE',)),
    Dam('Mansour Eddahbi', (-6.88, 30.85, -6.66, 31.00), ('MGRS-29RQQ',)),
    Dam('Hassan II', (-4.88, 32.76, -4.74, 32.88), ('MGRS-30SUB',)),
]
BY_NAME = {dam.name: dam for dam in DAMS}
