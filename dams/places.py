"""The ten reservoirs. Boxes come from satellite images of spring 2026, when most lakes were full."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Dam:
    name: str
    box: tuple          # west, south, east, north
    tiles: tuple        # Sentinel-2 grid squares that hold the lake
    rain_at: tuple      # latitude, longitude of a point in the mountains that feed it

    @property
    def key(self):
        return self.name.lower().replace(' ', '_')


DAMS = [
    Dam('Al Wahda', (-5.23, 34.48, -4.87, 34.74), ('MGRS-30STD', 'MGRS-30SUD'), (34.75, -4.90)),
    Dam('Al Massira', (-7.66, 32.28, -7.30, 32.52), ('MGRS-29SPR',), (32.40, -6.30)),
    Dam('Bin El Ouidane', (-6.49, 32.03, -6.28, 32.16), ('MGRS-29SQR',), (32.00, -5.90)),
    Dam('Idriss Ier', (-4.78, 34.06, -4.49, 34.19), ('MGRS-30SUC',), (34.00, -4.20)),
    Dam('Sidi Mohammed Ben Abdellah', (-6.80, 33.74, -6.56, 34.00), ('MGRS-29SQT',), (33.50, -6.30)),
    Dam('Oued El Makhazine', (-5.86, 34.87, -5.61, 35.05), ('MGRS-29SQU',), (35.00, -5.50)),
    Dam('Ahmed El Hansali', (-5.92, 32.64, -5.76, 32.82), ('MGRS-30STB',), (32.90, -5.50)),
    Dam('Dar Khrofa', (-5.84, 35.19, -5.62, 35.38), ('MGRS-30STE',), (35.25, -5.55)),
    Dam('Mansour Eddahbi', (-6.88, 30.85, -6.66, 31.00), ('MGRS-29RQQ',), (31.40, -6.60)),
    Dam('Hassan II', (-4.88, 32.76, -4.74, 32.88), ('MGRS-30SUB',), (32.60, -5.00)),
]
BY_NAME = {dam.name: dam for dam in DAMS}
