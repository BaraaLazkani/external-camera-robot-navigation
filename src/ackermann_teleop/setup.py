from setuptools import setup

package_name = 'ackermann_teleop'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='user',
    maintainer_email='user@example.com',
    description='Teleoperation nodes for Ackermann VLA robot',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'keyboard_teleop = ackermann_teleop.keyboard_teleop:main',
            'joystick_teleop = ackermann_teleop.joystick_teleop:main',
            'ackermann_cmd_relay = ackermann_teleop.ackermann_cmd_relay:main',
        ],
    },
)
