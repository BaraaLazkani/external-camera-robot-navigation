from setuptools import find_packages, setup

package_name = 'pipeline'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/pipeline']),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/navigation.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Baraa Lazkani',
    maintainer_email='baraa@todo.com',
    description='Vision-Based External Localization — pipeline package',
    license='MIT',
    entry_points={
        'console_scripts': [
            'mission_node = pipeline.mission_node:main',
            'video_recorder_node = pipeline.video_recorder_node:main',
        ],
    },
)
