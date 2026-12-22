from setuptools import find_packages, setup

package_name = 'mapping'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/mapping']),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/map_params.yaml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Baraa Lazkani',
    maintainer_email='baraa@todo.com',
    description='Vision-Based External Localization — mapping package',
    license='MIT',
    entry_points={
        'console_scripts': [
            'occupancy_grid_node = mapping.occupancy_grid_node:main',
        ],
    },
)
