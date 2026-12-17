from setuptools import find_packages, setup

package_name = 'trex_eval'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='emptypea',
    maintainer_email='tarapreeth98@gmail.com',
    description='TODO: Package description',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': ['drift_monitor = trex_eval.drift_monitor:main', 
                            'run_recorder = trex_eval.run_recorder:main',
                            'imu_stats = trex_eval.imu_stats:main',
                            'gyro_bias_injector = trex_eval.gyro_bias_injector:main',
                            'gyro_dropout = trex_eval.gyro_dropout:main',
                            'odom_cov_relay = trex_eval.odom_cov_relay:main',],
    },
)
