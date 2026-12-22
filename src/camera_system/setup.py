from setuptools import find_packages, setup

package_name = 'camera_system'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/camera_system']),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/camera_params.yaml']),
        ('share/' + package_name + '/launch', ['launch/camera_system.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Baraa Lazkani',
    maintainer_email='baraa@todo.com',
    description='Vision-Based External Localization — camera_system package',
    license='MIT',
    entry_points={
        'console_scripts': [
            'camera_info_publisher       = camera_system.camera_info_publisher:main',
            'camera_viewer               = camera_system.camera_viewer:main',
            'build_projection_matrices   = camera_system.projection_matrix_builder:main',
            'dataset_collector           = camera_system.dataset_collector:main',
            'robot_detector                    = camera_system.robot_detector:main',
            'triangulation_dataset_collector   = camera_system.triangulation_dataset_collector:main',
            'triangulation_node                = camera_system.triangulation_node:main',
        ],
    },
)
